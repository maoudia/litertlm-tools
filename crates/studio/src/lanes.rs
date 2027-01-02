//! Lanes: one more model on each accelerator the chat leaves free, so the
//! GPU, the NPU and the CPU can all work at the same time. A lane is a
//! `litert-lm serve` of its own, with its own state folder under
//! `lanes/<backend>`, so its pid, port, log and model never mix with those
//! of the main server. It only listens on this computer.

use std::collections::HashSet;
use std::sync::{Arc, Condvar, Mutex, MutexGuard, PoisonError};
use std::time::Duration;

use lmkit_core::{config, openai, platform, supervisor};

use crate::ServerCmds;
use crate::engine::{self, Backend, ModelRow};

/// Where a request can be sent: a model, loaded on one accelerator.
#[derive(Clone, Debug, PartialEq, Eq)]
pub struct Seat {
    pub backend: Backend,
    pub host: String,
    pub port: u16,
    /// `id,backend`, as the server takes it.
    pub spec: String,
}

/// Held while the lane of a backend loads: a second start waits its turn.
static LOADING: [Mutex<()>; 3] = [const { Mutex::new(()) }; 3];
/// Held while its process is replaced, so a stop never falls between a server
/// and the note of its pid.
static CHANGING: [Mutex<()>; 3] = [const { Mutex::new(()) }; 3];

fn hold(locks: &'static [Mutex<()>; 3], backend: Backend) -> MutexGuard<'static, ()> {
    locks[backend as usize]
        .lock()
        .unwrap_or_else(PoisonError::into_inner)
}

#[derive(Clone, Debug)]
pub struct Lane {
    pub backend: Backend,
    /// The lane's own server; its log and status are read like the main one's.
    pub cmds: ServerCmds,
    main: ServerCmds,
}

impl Lane {
    pub fn new(main: &ServerCmds, backend: Backend) -> Self {
        Self {
            backend,
            cmds: ServerCmds {
                state_dir: main.state_dir.join("lanes").join(backend.id()),
                ..main.clone()
            },
            main: main.clone(),
        }
    }

    fn config(&self) -> config::FileConfig {
        config::load(&config::path(&self.cmds.state_dir)).unwrap_or_default()
    }

    /// The model it holds, or held last.
    pub fn model(&self) -> Option<String> {
        self.config().model
    }

    /// The lane's process, while it runs.
    fn pid(&self) -> Option<u32> {
        let pid = supervisor::status(&self.cmds.state_dir).ok()??;
        (!self.stranger(pid)).then_some(pid)
    }

    /// Whether `pid` is another program's by now: lanes outlive the app, and
    /// after a restart of the computer their pids are given out again.
    fn stranger(&self, pid: u32) -> bool {
        let port = format!("--port {}", self.config().port.unwrap_or_default());
        platform::process_identity(pid)
            .is_some_and(|name| !name.contains("litert") && !name.contains(&port))
    }

    /// Where the lane is and the model it holds. A server left without one,
    /// by an app that ended while it loaded, is stopped.
    pub fn look(&self) -> (Option<Seat>, Option<String>) {
        let model = self.model();
        if model.is_none()
            && self.pid().is_some()
            && LOADING[self.backend as usize].try_lock().is_ok()
        {
            let _ = self.stop();
        }
        (self.seat(), model)
    }

    /// Where to send work, once the lane runs and its model is loaded.
    pub fn seat(&self) -> Option<Seat> {
        let id = self.model()?;
        self.pid()?;
        let status = self.cmds.status().ok()?;
        Some(Seat {
            backend: self.backend,
            host: status.host,
            port: status.port,
            spec: format!("{id},{}", self.backend.id()),
        })
    }

    /// Start the lane with model `id` and load it, in place of the one it
    /// has. Slow: call it off the UI thread.
    pub fn start(&self, id: &str) -> Result<Seat, String> {
        let port = std::net::TcpListener::bind((supervisor::DEFAULT_HOST, 0))
            .and_then(|free| free.local_addr())
            .map(|address| address.port());
        self.start_on(port, id)
    }

    pub(crate) fn start_on(&self, port: std::io::Result<u16>, id: &str) -> Result<Seat, String> {
        let _loading = hold(&LOADING, self.backend);
        let changing = hold(&CHANGING, self.backend);
        self.end()?;
        let dir = &self.cmds.state_dir;
        let port = std::fs::create_dir_all(dir)
            .and(port)
            .map_err(|e| format!("cannot prepare {}: {e}", dir.display()))?;
        // No model yet: the lane takes no work until it is loaded.
        let mut cfg = config::FileConfig {
            host: Some(supervisor::DEFAULT_HOST.into()),
            port: Some(port),
            binary: config::load(&config::path(&self.main.state_dir))?.binary,
            ..Default::default()
        };
        config::save(&config::path(dir), &cfg)?;
        let started = self.cmds.start(None);
        drop(changing);
        let loaded = started.and_then(|_| {
            openai::wait_ready(supervisor::DEFAULT_HOST, port, supervisor::READY_TIMEOUT)?;
            engine::load(id, Some(self.backend), &[], |spec| {
                openai::chat(supervisor::DEFAULT_HOST, port, spec, "Hi", None, Some(1)).map(|_| ())
            })
        });
        let _changing = hold(&CHANGING, self.backend);
        let ready = loaded.and_then(|spec| {
            self.pid().ok_or("it was stopped while it loaded")?;
            cfg.model = Some(id.into());
            config::save(&config::path(dir), &cfg)?;
            Ok(Seat {
                backend: self.backend,
                host: supervisor::DEFAULT_HOST.into(),
                port,
                spec,
            })
        });
        if ready.is_err() {
            // A lane that is no use must not keep its memory.
            let _ = self.end();
        }
        ready
    }

    pub fn stop(&self) -> Result<bool, String> {
        let _changing = hold(&CHANGING, self.backend);
        self.end()
    }

    fn end(&self) -> Result<bool, String> {
        let dir = &self.cmds.state_dir;
        if supervisor::status(dir)?.is_some_and(|pid| self.stranger(pid)) {
            let _ = std::fs::remove_file(supervisor::pid_file(dir));
        }
        self.cmds.stop()
    }
}

/// The three lanes, in the order work is given to them.
pub fn all(main: &ServerCmds) -> [Lane; 3] {
    Backend::AUTO.map(|backend| Lane::new(main, backend))
}

/// Stop every lane and the main server; the first failure is reported once
/// all were tried.
pub fn stop_all(main: &ServerCmds) -> Result<(), String> {
    let lanes = all(main).map(|lane| lane.stop());
    let stopped: Vec<_> = lanes.into_iter().chain([main.stop()]).collect();
    stopped.into_iter().try_for_each(|one| one.map(|_| ()))
}

/// One `litert-lm` server this app runs.
#[derive(Clone, Debug, Default, PartialEq)]
pub struct Served {
    /// The lane it is; none for the main server, which the chat uses.
    pub lane: Option<Backend>,
    /// Where its model is; none when that is not known.
    pub backend: Option<Backend>,
    /// The id of its model; none while there is none yet.
    pub model: Option<String>,
    pub address: String,
    pub bytes: Option<u64>,
    pub uptime: Option<String>,
}

/// Every server that runs now, the main one first.
pub fn served(main: &ServerCmds) -> Vec<Served> {
    let one = |cmds: &ServerCmds, pid: u32, lane, spec: Option<String>| {
        let status = cmds.status().ok()?;
        let (id, backend) = spec.as_deref().map(engine::split_spec).unzip();
        let (bytes, uptime) = crate::ui::system::process(pid);
        Some(Served {
            lane,
            backend: lane.or(backend.flatten()),
            model: id.map(String::from),
            address: format!("{}:{}", status.host, status.port),
            bytes,
            uptime,
        })
    };
    let first = main.status().ok().and_then(|status| {
        let spec = engine::read_active(&main.state_dir);
        one(main, status.pid?, None, spec)
    });
    let lanes = all(main).into_iter().filter_map(|lane| {
        let pid = lane.pid()?;
        one(&lane.cmds, pid, Some(lane.backend), lane.model())
    });
    first.into_iter().chain(lanes).collect()
}

/// The models `backend` can run, builds made for it alone first, and of those
/// the one with the largest context `window`.
pub fn fitting(
    rows: &[ModelRow],
    backend: Backend,
    window: impl Fn(&str) -> Option<u32>,
) -> Vec<String> {
    let mut fit: Vec<&ModelRow> = rows.iter().filter(|r| r.runs.contains(&backend)).collect();
    fit.sort_by_key(|r| (r.runs.len(), std::cmp::Reverse(window(&r.id))));
    fit.into_iter().map(|r| r.id.clone()).collect()
}

#[derive(Debug, Default)]
struct Room {
    busy: HashSet<Backend>,
    /// Seats of lanes stopped since: an agent that waited must not take one.
    gone: Vec<Seat>,
    /// Who waits, longest first, and the accelerators that would do.
    line: Vec<(u64, Vec<Backend>)>,
    /// The last number given to one who waits.
    number: u64,
}

/// Shares the seats between agents, one agent a seat.
#[derive(Clone, Debug, Default)]
pub struct Pool(Arc<(Mutex<Room>, Condvar)>);

/// A seat taken; dropping it gives it back.
#[derive(Debug)]
pub struct Claim {
    pub seat: Seat,
    pool: Pool,
}

impl Pool {
    /// Take the first free one of `seats`, waiting for one while they are all
    /// taken. First come, first served. `None` when there is no seat left, or once `stopped`.
    pub fn claim(&self, seats: &[Seat], stopped: impl Fn() -> bool) -> Option<Claim> {
        let (room, freed) = &*self.0;
        let mut taken = room.lock().unwrap_or_else(PoisonError::into_inner);
        taken.number += 1;
        let number = taken.number;
        let wanted = seats.iter().map(|s| s.backend).collect();
        taken.line.push((number, wanted));
        loop {
            let mut open = seats.iter().filter(|s| !taken.gone.contains(s)).peekable();
            let over = open.peek().is_none() || stopped();
            let free = |seat: &&Seat| {
                let mut before = taken.line.iter().take_while(|(n, _)| *n != number);
                !taken.busy.contains(&seat.backend)
                    && !before.any(|(_, wanted)| wanted.contains(&seat.backend))
            };
            let seat = open.find(free).filter(|_| !over).cloned();
            if over || seat.is_some() {
                taken.line.retain(|(n, _)| *n != number);
                taken.busy.extend(seat.as_ref().map(|s| s.backend));
                // The next in line may have waited for this one only.
                freed.notify_all();
                return seat.map(|seat| Claim {
                    seat,
                    pool: self.clone(),
                });
            }
            taken = freed
                .wait_timeout(taken, Duration::from_millis(200))
                .unwrap_or_else(PoisonError::into_inner)
                .0;
        }
    }

    pub fn busy(&self, backend: Backend) -> bool {
        let room = self.0.0.lock().unwrap_or_else(PoisonError::into_inner);
        room.busy.contains(&backend)
    }

    /// A lane went from seat `old` to seat `new`, either of which may be none.
    pub fn moved(&self, old: Option<Seat>, new: Option<&Seat>) {
        let mut room = self.0.0.lock().unwrap_or_else(PoisonError::into_inner);
        room.gone.extend(old);
        room.gone.retain(|seat| Some(seat) != new);
    }
}

impl Drop for Claim {
    fn drop(&mut self) {
        let (room, freed) = &*self.pool.0;
        room.lock()
            .unwrap_or_else(PoisonError::into_inner)
            .busy
            .remove(&self.seat.backend);
        freed.notify_all();
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    fn seat(backend: Backend) -> Seat {
        Seat {
            backend,
            host: "127.0.0.1".into(),
            port: 1,
            spec: format!("m,{}", backend.id()),
        }
    }

    #[test]
    fn agents_get_a_seat_each_and_the_next_one_waits_for_a_free_one() {
        let pool = Pool::default();
        let seats = [seat(Backend::Npu), seat(Backend::Cpu)];
        let first = pool.claim(&seats, || false).unwrap();
        let second = pool.claim(&seats, || false).unwrap();
        assert_eq!(first.seat.backend, Backend::Npu);
        assert_eq!(second.seat.backend, Backend::Cpu);
        assert!(pool.busy(Backend::Npu) && !pool.busy(Backend::Gpu));
        let waiting = {
            let (pool, seats) = (pool.clone(), seats.clone());
            std::thread::spawn(move || pool.claim(&seats, || false).unwrap().seat.backend)
        };
        std::thread::sleep(Duration::from_millis(50));
        assert!(!waiting.is_finished());
        drop(second);
        assert_eq!(waiting.join().unwrap(), Backend::Cpu);
        assert!(!pool.busy(Backend::Cpu), "a finished agent gives it back");
    }

    #[test]
    fn no_seat_or_a_stop_ends_the_wait() {
        let pool = Pool::default();
        assert!(pool.claim(&[], || false).is_none());
        let only = [seat(Backend::Cpu)];
        let _held = pool.claim(&only, || false).unwrap();
        let asked = std::cell::Cell::new(0);
        let stop = || {
            asked.set(asked.get() + 1);
            asked.get() > 1
        };
        assert!(pool.claim(&only, stop).is_none());
    }

    #[test]
    fn a_waiting_agent_does_not_take_the_seat_of_a_stopped_lane() {
        let pool = Pool::default();
        let (npu, cpu) = (seat(Backend::Npu), seat(Backend::Cpu));
        pool.moved(Some(npu.clone()), None);
        let got = pool.claim(&[npu.clone(), cpu], || false).unwrap();
        assert_eq!(got.seat.backend, Backend::Cpu);
        let only = std::slice::from_ref(&npu);
        assert!(pool.claim(only, || false).is_none());
        pool.moved(None, Some(&npu));
        assert!(pool.claim(only, || false).is_some(), "it is back");
    }

    #[test]
    fn those_who_wait_go_in_the_order_they_came() {
        let pool = Pool::default();
        let seat = |backend| Seat {
            backend,
            host: "h".into(),
            port: 1,
            spec: "m".into(),
        };
        let (npu, gpu) = (seat(Backend::Npu), seat(Backend::Gpu));
        let first = pool.claim(std::slice::from_ref(&npu), || false).unwrap();
        let order = Mutex::new(Vec::new());
        std::thread::scope(|scope| {
            for n in 0..4 {
                let (pool, npu, order) = (&pool, &npu, &order);
                scope.spawn(move || {
                    // The second gives up, and holds no one back.
                    let claim = pool.claim(std::slice::from_ref(npu), || n == 1);
                    order.lock().unwrap().extend(claim.map(|_| n));
                });
                while pool.0.0.lock().unwrap().number < n + 2 {
                    std::thread::yield_now();
                }
            }
            // No one waits for the GPU.
            assert!(pool.claim(&[npu.clone(), gpu], || false).is_some());
            drop(first);
        });
        assert_eq!(*order.lock().unwrap(), [0, 2, 3]);
        assert!(pool.0.0.lock().unwrap().line.is_empty());
    }

    #[test]
    fn a_lane_is_offered_the_models_it_can_run() {
        let row = |id: &str, runs| ModelRow {
            id: id.into(),
            size: String::new(),
            modified: String::new(),
            runs,
        };
        let rows = [
            row("any", &[Backend::Gpu, Backend::Cpu][..]),
            row("apple", &[Backend::Npu]),
            row("apple-32k", &[Backend::Npu]),
            row("metal", &[Backend::Gpu]),
        ];
        let window = |id: &str| match id {
            "apple" => Some(4096),
            "metal" => None,
            _ => Some(32768),
        };
        let fit = |backend| fitting(&rows, backend, window);
        assert_eq!(fit(Backend::Gpu), ["metal", "any"]);
        assert_eq!(fit(Backend::Npu), ["apple-32k", "apple"]);
        assert_eq!(fit(Backend::Cpu), ["any"]);
    }

    #[cfg(unix)]
    mod processes {
        use super::*;
        use crate::ui::testing::Sandbox;

        fn main_of(sandbox: &Sandbox) -> ServerCmds {
            ServerCmds {
                state_dir: sandbox.state(),
                bin_env: sandbox.env.bin_env.clone(),
                home: sandbox.env.home.clone(),
                cwd: sandbox.env.cwd.clone(),
            }
        }

        /// The stand-in HTTP server answers for the fake process.
        fn port_of(main: &ServerCmds) -> u16 {
            main.status().unwrap().port
        }

        #[test]
        fn a_lane_runs_beside_the_main_server_and_leaves_no_trace_when_stopped() {
            let sandbox = Sandbox::new();
            let main = main_of(&sandbox);
            let lane = Lane::new(&main, Backend::Npu);
            assert_eq!((lane.seat(), lane.model()), (None, None));
            let got = lane.start_on(Ok(port_of(&main)), "alpha").unwrap();
            assert_eq!(got.spec, "alpha,npu");
            assert_eq!(lane.seat(), Some(got));
            let saved = config::load(&config::path(&lane.cmds.state_dir)).unwrap();
            assert_eq!(saved.host.as_deref(), Some(supervisor::DEFAULT_HOST));
            assert!(!main.status().unwrap().running, "the main one is untouched");
            let seen = served(&main);
            assert_eq!(seen.len(), 1);
            assert_eq!(seen[0].lane, Some(Backend::Npu));
            assert_eq!(seen[0].model.as_deref(), Some("alpha"));
            // The main server comes first, once it runs.
            main.start(None).unwrap();
            assert_eq!(served(&main)[0].model, None, "it has no model yet");
            engine::write_active(&main.state_dir, Some("beta,cpu"));
            let seen = served(&main);
            assert_eq!((seen.len(), seen[0].lane), (2, None));
            assert_eq!(seen[0].backend, Some(Backend::Cpu));
            assert_eq!(seen[0].model.as_deref(), Some("beta"));
            stop_all(&main).unwrap();
            assert_eq!(lane.seat(), None);
            assert_eq!(lane.model().as_deref(), Some("alpha"), "remembered");
        }

        #[test]
        fn a_model_that_does_not_load_leaves_no_server_behind() {
            let sandbox = Sandbox::new();
            sandbox.serve(|request| {
                if request.starts_with("POST") {
                    (500, r#"{"error":{"message":"Signature not found"}}"#.into())
                } else {
                    (200, r#"{"data":[]}"#.into())
                }
            });
            let main = main_of(&sandbox);
            let lane = Lane::new(&main, Backend::Cpu);
            let error = lane.start_on(Ok(port_of(&main)), "alpha").unwrap_err();
            assert!(error.contains("could not load on CPU"), "{error}");
            assert!(!lane.cmds.status().unwrap().running);
        }

        #[test]
        fn a_pid_given_to_another_program_since_is_not_the_lane() {
            let sandbox = Sandbox::new();
            let main = main_of(&sandbox);
            let lane = Lane::new(&main, Backend::Gpu);
            lane.start_on(Ok(port_of(&main)), "alpha").unwrap();
            lane.stop().unwrap();
            let mut other = std::process::Command::new("sleep")
                .arg("30")
                .spawn()
                .unwrap();
            let file = supervisor::pid_file(&lane.cmds.state_dir);
            std::fs::write(&file, other.id().to_string()).unwrap();
            assert_eq!(lane.seat(), None);
            stop_all(&main).unwrap();
            assert!(!file.exists());
            assert!(platform::alive(other.id()), "it is left alone");
            other.kill().unwrap();
            other.wait().unwrap();
        }

        #[test]
        fn a_server_left_without_its_model_is_stopped_when_found() {
            let sandbox = Sandbox::new();
            let main = main_of(&sandbox);
            let lane = Lane::new(&main, Backend::Npu);
            lane.cmds.start(None).unwrap();
            assert!(lane.pid().is_some());
            // Another test may be loading on the same accelerator.
            while lane.pid().is_some() {
                assert_eq!(lane.look(), (None, None));
            }
        }

        #[test]
        fn a_lane_stopped_while_it_loads_stays_down() {
            let sandbox = Sandbox::new();
            let main = main_of(&sandbox);
            let lane = Lane::new(&main, Backend::Cpu);
            let loading = lane.clone();
            sandbox.serve(move |request| {
                if request.starts_with("POST") {
                    loading.stop().unwrap();
                }
                (200, r#"{"choices":[{"message":{"content":"hi"}}]}"#.into())
            });
            let error = lane.start_on(Ok(port_of(&main)), "alpha").unwrap_err();
            assert!(error.contains("stopped while it loaded"), "{error}");
            assert_eq!(lane.look(), (None, None));
        }

        #[test]
        fn a_folder_that_cannot_be_made_or_a_bad_config_is_reported() {
            let sandbox = Sandbox::new();
            let main = main_of(&sandbox);
            std::fs::write(sandbox.state().join("lanes"), "in the way").unwrap();
            let error = Lane::new(&main, Backend::Gpu).start("alpha").unwrap_err();
            assert!(error.contains("cannot prepare"), "{error}");
            std::fs::remove_file(sandbox.state().join("lanes")).unwrap();
            std::fs::write(sandbox.state().join("config.toml"), "port = [").unwrap();
            assert!(Lane::new(&main, Backend::Gpu).start("alpha").is_err());
        }
    }
}
