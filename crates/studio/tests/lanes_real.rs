//! Three real models at work at the same time. Needs `litert-lm`, and one
//! installed model for each accelerator, so it only runs when asked:
//! `LANES="gpu=<id>,npu=<id>,cpu=<id>" cargo test -p lmkit-studio --test lanes_real -- --ignored --nocapture`

use std::time::Instant;

use lmkit_studio::ServerCmds;
use lmkit_studio::agent::{self, Job, Watch};
use lmkit_studio::lanes::{self, Pool};
use lmkit_studio::tools::{Approval, Context, Enabled};

#[test]
#[ignore = "needs real models"]
fn every_accelerator_answers_at_the_same_time() {
    let picked = std::env::var("LANES").expect("LANES=gpu=<id>,npu=<id>,cpu=<id>");
    let dir = tempfile::tempdir().unwrap();
    std::fs::write(dir.path().join("note.txt"), "The code word is pelican.").unwrap();
    let main = ServerCmds {
        state_dir: dir.path().join("state"),
        bin_env: std::env::var("LITERT_LM_BIN").ok(),
        home: std::env::var("HOME").unwrap().into(),
        cwd: std::env::current_dir().unwrap(),
    };
    let began = Instant::now();
    let seats: Vec<_> = std::thread::scope(|scope| {
        let starts = lanes::all(&main).map(|lane| {
            let id = picked
                .split(',')
                .find_map(|one| one.strip_prefix(&format!("{}=", lane.backend.id())))
                .unwrap()
                .to_string();
            scope.spawn(move || lane.start(&id))
        });
        starts.map(|one| one.join().unwrap()).into_iter().collect()
    });
    println!("three lanes up in {:.1?}", began.elapsed());
    for (lane, seat) in lanes::all(&main).iter().zip(&seats) {
        if seat.is_err() {
            println!("{:?}: {}", lane.backend, lane.cmds.logs_tail(20).unwrap());
        }
    }
    let context = Context {
        home: dir.path().into(),
        folder: dir.path().into(),
        enabled: Enabled {
            shell: true,
            approval: Approval::Reads,
            ..Default::default()
        },
        agent: None,
    };
    let seats: Result<Vec<_>, _> = seats.into_iter().collect();
    let ran = seats.map(|seats| {
        let config = agent::Config {
            watch: Watch::default(),
            seats,
            chat: None,
            pool: Pool::default(),
            windows: Default::default(),
        };
        [Job::Builder, Job::Team].map(|job| {
            let began = Instant::now();
            let answers: Vec<_> = std::thread::scope(|scope| {
                let runs: Vec<_> = (0..3)
                    .map(|_| {
                        let watch = Watch::default();
                        let config = agent::Config {
                            watch: watch.clone(),
                            ..config.clone()
                        };
                        let context = &context;
                        scope.spawn(move || {
                            let task = "Read the file note.txt and tell me the code word.";
                            (agent::run(&config, context, job, task), watch)
                        })
                    })
                    .collect();
                runs.into_iter().map(|run| run.join().unwrap()).collect()
            });
            println!("three {job:?} tasks done in {:.1?}", began.elapsed());
            answers
        })
    });
    lanes::stop_all(&main).unwrap();
    let [ran, teams] = ran.unwrap();
    for (answer, watch) in &ran {
        println!("{:?} {answer:?}", watch.at());
    }
    let mut at = std::collections::HashSet::new();
    for (answer, watch) in teams {
        for step in watch.steps() {
            println!("{:?} {}", step.took.unwrap(), step.text);
            at.extend(step.heads.then_some(step.text));
        }
        let answer = answer.unwrap();
        println!("=> {answer}\n");
        assert!(answer.contains("**Review:**"));
    }
    for chip in ["GPU", "NPU", "CPU"] {
        assert!(at.iter().any(|who| who.ends_with(chip)), "{at:?}");
    }
    let used: std::collections::HashSet<_> = ran.iter().map(|(_, w)| w.at().unwrap().0).collect();
    assert_eq!(used.len(), 3, "each had an accelerator of its own");
    for (answer, _) in ran {
        assert!(answer.unwrap().to_lowercase().contains("pelican"));
    }
}
