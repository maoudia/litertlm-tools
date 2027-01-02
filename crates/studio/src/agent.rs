//! A helper the chat model can hand a task to. It works in a window of its
//! own, so what it reads and runs never fills the chat's, and only a short
//! answer comes back. On an NPU the model is small and its first prefill is
//! slow: the prompt is lean and the same model is reused, already warm.

use lmkit_core::openai::{Extras, HistoryMsg, Role, ToolCall, chat_stream_with_history};

use std::time::{Duration, Instant};

use crate::engine::Backend;
use crate::lanes::{Pool, Seat};
use crate::tools::{self, Context, Enabled};

/// A call waiting for the user's yes or no, and where to send it.
type Question = (ToolCall, std::sync::mpsc::Sender<bool>);

/// An accelerator, and the speed last reached there in tokens a second.
type Place = (Backend, Option<f64>);

/// What an agent is for: how it is told to work and which tools it gets.
#[derive(Clone, Copy, Debug, Default, PartialEq, Eq)]
pub enum Job {
    Scout,
    /// May use every tool that is on.
    #[default]
    Builder,
    Reviewer,
    /// All three on one task: the scout's facts go to the builder, whose work
    /// the reviewer checks and can send back once.
    Team,
}

impl Job {
    pub const ALL: [Job; 4] = [Job::Scout, Job::Builder, Job::Reviewer, Job::Team];

    /// The name the model gives; anything else is a builder.
    pub fn named(name: &str) -> Self {
        let same = |job: &Job| job.id() == name;
        Self::ALL.into_iter().find(same).unwrap_or_default()
    }

    pub fn id(self) -> &'static str {
        match self {
            Job::Scout => "scout",
            Job::Builder => "builder",
            Job::Reviewer => "reviewer",
            Job::Team => "team",
        }
    }

    pub fn label(self) -> &'static str {
        match self {
            Job::Scout => "Scout",
            Job::Builder => "Builder",
            Job::Reviewer => "Reviewer",
            Job::Team => "Team",
        }
    }

    pub fn icon(self) -> &'static str {
        match self {
            Job::Scout => "search",
            Job::Builder => "pencil",
            Job::Reviewer => "check",
            Job::Team => "fork",
        }
    }

    pub fn about(self) -> &'static str {
        match self {
            Job::Scout => "Finds facts in files, commands and the web.",
            Job::Builder => "Does the work, with every tool that is on.",
            Job::Reviewer => "Checks work and says what is wrong.",
            Job::Team => "Scout, then Builder, then Reviewer, who can send it back once.",
        }
    }

    fn system(self) -> &'static str {
        match self {
            Job::Scout => {
                "You are a scout for another assistant. Find the facts the task needs with the \
                 tools. Change nothing. Reply with the facts found and where they are, and \
                 nothing else."
            }
            Job::Reviewer => {
                "You are a reviewer for another assistant. Check the work against the task, with \
                 the tools when you need them. Change nothing. Reply with one line: OK: and why \
                 it is right, or FIX: and what is wrong."
            }
            Job::Builder | Job::Team => {
                "You help another assistant with one task. Use the tools when you need them, \
                 then reply with the result and nothing else."
            }
        }
    }

    /// Whether it may use tool `name`.
    fn may(self, name: &str) -> bool {
        name != "write_file" || matches!(self, Job::Builder | Job::Team)
    }
}

/// One thing an agent did or is doing.
#[derive(Clone, Debug, PartialEq)]
pub struct Step {
    pub icon: &'static str,
    pub text: String,
    /// An agent takes over: the steps after it are its own.
    pub heads: bool,
    pub began: Instant,
    /// How long it took, once it has ended.
    pub took: Option<Duration>,
}

/// What a helper has done so far, and the way to stop it; shared with the
/// card that shows it.
#[derive(Clone, Debug, Default)]
pub struct Watch {
    steps: std::sync::Arc<std::sync::Mutex<Vec<Step>>>,
    stop: std::sync::Arc<std::sync::atomic::AtomicBool>,
    /// A call waiting for the user's yes or no, and where to send it.
    asking: std::sync::Arc<std::sync::Mutex<Option<Question>>>,
    /// The accelerator it works on, and how fast it last wrote there.
    at: std::sync::Arc<std::sync::Mutex<Option<Place>>>,
    /// What it may do, once that has changed since it started.
    rules: std::sync::Arc<std::sync::Mutex<Option<Enabled>>>,
}

/// A watch whose agent stops when it is dropped: one that nobody can see or
/// answer any more must not go on, nor keep its accelerator.
#[derive(Debug, Default)]
pub struct Watched(pub Watch);

impl Drop for Watched {
    fn drop(&mut self) {
        self.0.stop();
    }
}

impl Watch {
    /// The accelerator it works on (none while it waits for a free one) and
    /// its writing speed, in tokens a second.
    pub fn at(&self) -> Option<Place> {
        *self.at.lock().unwrap()
    }

    /// The tools or the approval level changed: that holds for this agent too.
    pub fn follow_rules(&self, enabled: &Enabled) {
        *self.rules.lock().unwrap() = Some(enabled.clone());
    }

    /// The rules in force, `first` being those it started with. No agent
    /// starts another.
    fn rules(&self, first: &Enabled) -> Enabled {
        let changed = self.rules.lock().unwrap().clone();
        Enabled {
            agents: false,
            ..changed.unwrap_or_else(|| first.clone())
        }
    }

    pub(crate) fn sits(&self, backend: Backend, speed: Option<f64>) {
        *self.at.lock().unwrap() = Some((backend, speed));
    }

    /// Begin a step, which ends the one before.
    pub fn log(&self, icon: &'static str, text: impl Into<String>) {
        self.begin(icon, text.into(), false);
    }

    fn begin(&self, icon: &'static str, text: String, heads: bool) {
        self.rest();
        self.steps.lock().unwrap().push(Step {
            icon,
            text,
            heads,
            began: Instant::now(),
            took: None,
        });
    }

    /// Say more of the step under way.
    fn amend(&self, change: impl FnOnce(&str) -> String) {
        if let Some(step) = self.steps.lock().unwrap().last_mut() {
            step.text = change(&step.text);
        }
    }

    /// The step under way is over.
    fn rest(&self) {
        if let Some(step) = self.steps.lock().unwrap().last_mut() {
            step.took.get_or_insert(step.began.elapsed());
        }
    }

    /// What it did and is doing, oldest first.
    pub fn steps(&self) -> Vec<Step> {
        self.steps.lock().unwrap().clone()
    }

    /// From its first step to now, or to the end of its last one.
    pub fn time(&self) -> Option<Duration> {
        let steps = self.steps.lock().unwrap();
        let (first, last) = steps.first().zip(steps.last())?;
        let end = last
            .took
            .map_or_else(Instant::now, |took| last.began + took);
        Some(end.duration_since(first.began))
    }

    /// Wait for the user to allow `call`; a stop counts as no.
    fn ask(&self, call: &ToolCall) -> bool {
        let (tx, rx) = std::sync::mpsc::channel();
        *self.asking.lock().unwrap() = Some((call.clone(), tx));
        let said = loop {
            match rx.recv_timeout(std::time::Duration::from_millis(200)) {
                Ok(yes) => break yes,
                Err(std::sync::mpsc::RecvTimeoutError::Timeout) if !self.stopped() => {}
                Err(_) => break false,
            }
        };
        self.asking.lock().unwrap().take();
        said
    }

    /// End the step under way as if it had taken `took`.
    #[cfg(all(test, unix))]
    pub fn rest_for_test(&self, took: Duration) {
        self.steps.lock().unwrap().last_mut().unwrap().took = Some(took);
    }

    #[cfg(test)]
    pub fn ask_for_test(&self, name: &str) -> bool {
        self.ask(&ToolCall {
            id: "q".into(),
            name: name.into(),
            arguments: "{}".into(),
        })
    }

    /// The call waiting for an answer.
    pub fn pending(&self) -> Option<ToolCall> {
        let asking = self.asking.lock().unwrap();
        asking.as_ref().map(|(call, _)| call.clone())
    }

    /// The user's answer to [`Watch::pending`].
    pub fn answer(&self, yes: bool) {
        let asking = self.asking.lock().unwrap().take();
        if let Some((_, tx)) = asking {
            let _ = tx.send(yes);
        }
    }

    pub fn stop(&self) {
        self.stop.store(true, std::sync::atomic::Ordering::SeqCst);
    }

    pub fn stopped(&self) -> bool {
        self.stop.load(std::sync::atomic::Ordering::SeqCst)
    }
}

/// Where the helper asks, and how much it can hold.
#[derive(Clone, Debug)]
pub struct Config {
    pub watch: Watch,
    /// The models it may work on; it takes the first free one, in [`ORDER`].
    pub seats: Vec<Seat>,
    pub pool: Pool,
    /// The context window set for a spec, in tokens; else [`WINDOW`].
    pub windows: std::collections::HashMap<String, u64>,
}

/// What a model holds when nothing is known of it.
const WINDOW: u64 = 4096;

/// The least energy for the same task first. Above idle, a long prompt took
/// 44 J on the NPU, 108 J on the GPU, and far more on the CPU (M3 Max).
const ORDER: [Backend; 3] = [Backend::Npu, Backend::Gpu, Backend::Cpu];

pub const TOOL: &str = "run_agent";
const ROUNDS: usize = 6;
/// Characters to a token, where the server has not counted yet. Logs and code
/// have about 2, prose 4: low, so that the window is not overrun.
const CHARS_PER_TOKEN: usize = 2;
/// Characters of an agent's answer handed to the next one of a team.
const HANDED: usize = 2000;
/// Characters shown of a step.
pub(crate) const SHOWN: usize = 90;

/// What the model writes, and when it began.
struct Written<'a> {
    text: Vec<u8>,
    began: Option<Instant>,
    /// Shows it as it comes.
    watch: &'a Watch,
}

impl std::io::Write for Written<'_> {
    fn write(&mut self, piece: &[u8]) -> std::io::Result<usize> {
        self.began.get_or_insert_with(Instant::now);
        self.text.extend_from_slice(piece);
        let text = String::from_utf8_lossy(&self.text);
        if let Some(line) = text.lines().rfind(|line| !line.trim().is_empty()) {
            self.watch
                .amend(|_| cut(&crate::markdown::line(line), SHOWN));
        }
        Ok(piece.len())
    }

    fn flush(&mut self) -> std::io::Result<()> {
        Ok(())
    }
}

/// Run `task` to the end and give back its answer.
pub fn run(config: &Config, context: &Context, job: Job, task: &str) -> Result<String, String> {
    let result = match job {
        Job::Team => team(config, context, task),
        _ => work(config, context, job, task),
    };
    config.watch.rest();
    result
}

/// The three jobs one after the other. Each gives its model back when done, so
/// several tasks go through like an assembly line, every accelerator busy.
fn team(config: &Config, context: &Context, task: &str) -> Result<String, String> {
    let facts = work(config, context, Job::Scout, task)?;
    let facts = cut(&facts, HANDED);
    let build = format!("{task}\n\nFacts already found:\n{facts}");
    let check = |made: &str| {
        let made = cut(made, HANDED);
        let review = format!("The task was:\n{task}\n\nThe work to check:\n{made}");
        work(config, context, Job::Reviewer, &review)
    };
    let mut made = work(config, context, Job::Builder, &build)?;
    let mut said = check(&made)?;
    if objects(&said) {
        let again = format!(
            "{build}\n\nYour first answer:\n{}\n\nThe reviewer said:\n{}\n\nDo it again, \
             corrected.",
            cut(&made, HANDED),
            cut(&said, HANDED)
        );
        made = work(config, context, Job::Builder, &again)?;
        said = check(&made)?;
    }
    Ok(format!("{made}\n\n**Review:** {said}"))
}

/// Whether a review asks for a correction.
fn objects(said: &str) -> bool {
    said.lines()
        .any(|line| line.replace('*', "").trim().starts_with("FIX:"))
}

/// One agent, one model, one task.
fn work(config: &Config, context: &Context, job: Job, task: &str) -> Result<String, String> {
    let mut inner = context.clone();
    let mut seats = config.seats.clone();
    seats.sort_by_key(|seat| ORDER.iter().position(|b| *b == seat.backend));
    *config.watch.at.lock().unwrap() = None;
    let claim =
        config
            .pool
            .claim(&seats, || config.watch.stopped())
            .ok_or(if config.watch.stopped() {
                "stopped by the user"
            } else {
                "no model to ask"
            })?;
    let seat = &claim.seat;
    config.watch.sits(seat.backend, None);
    let who = format!("{} on the {}", job.label(), seat.backend.label());
    config.watch.begin(job.icon(), who, true);
    let tokens = config.windows.get(&seat.spec).copied().unwrap_or(WINDOW) as usize;
    // Past this the model must answer: the rest is for the answer.
    let most = tokens * 4 / 5;
    let count = |text: &str| text.chars().count().div_ceil(CHARS_PER_TOKEN);
    let mut used = count(task);
    let mut history = vec![message(Role::User, task)];
    let mut early = false;
    // It fell silent: one more request, without tools, for its answer.
    let mut silent = false;
    let mut round = 0;
    loop {
        if config.watch.stopped() {
            return Err("stopped by the user".into());
        }
        let full = (used * 100 / tokens.max(1)).min(100);
        config
            .watch
            .log("brain", format!("Thinking · window {full}% full"));
        early = early || used > most;
        // The last round, or a full window, has no tools: it must answer.
        let last = early || silent || round >= ROUNDS;
        // Without being told, a model kept from its tools writes out a call.
        if last && (silent || round > 0) {
            history.push(message(Role::User, "Answer now, from what you have."));
        }
        inner.enabled = config.watch.rules(&context.enabled);
        let extras = Extras {
            thinking: Some(false),
            tools: if last {
                Vec::new()
            } else {
                let mut offered = tools::builtin(&inner.enabled);
                offered.retain(|t| t["function"]["name"].as_str().is_some_and(|n| job.may(n)));
                offered
            },
            ..Extras::default()
        };
        let mut written = Written {
            text: Vec::new(),
            began: None,
            watch: &config.watch,
        };
        let reply = chat_stream_with_history(
            &seat.host,
            seat.port,
            &seat.spec,
            &history,
            "",
            Some(job.system()),
            None,
            &extras,
            &mut written,
        )?;
        if !reply.finished {
            return Err(format!("the {} model was stopped", seat.backend.label()));
        }
        let held = reply
            .usage
            .as_ref()
            .map(|usage| (usage.prompt_tokens + usage.completion_tokens) as usize);
        if let (Some(began), Some(usage)) = (written.began, reply.usage) {
            let speed = speed(usage.completion_tokens, began.elapsed());
            config.watch.sits(seat.backend, Some(speed));
        }
        let text = String::from_utf8_lossy(&written.text).trim().to_string();
        used = held.unwrap_or(used + count(&text));
        if text.is_empty() && (reply.calls.is_empty() || last) {
            if silent {
                return Err("the model gave no answer".into());
            }
            silent = true;
            continue;
        }
        if reply.calls.is_empty() || last {
            let note = if early {
                "[stopped early: its window was full]\n"
            } else {
                ""
            };
            return Ok(format!(
                "{note}{}",
                cut(&text, tokens * CHARS_PER_TOKEN / 4)
            ));
        }
        history.push(HistoryMsg {
            tool_calls: reply.calls.clone(),
            ..message(Role::Assistant, &text)
        });
        for call in &reply.calls {
            inner.enabled = config.watch.rules(&context.enabled);
            let (icon, text) = tools::phrase(call);
            config.watch.log(icon, text);
            // Same rules as the chat: what it would ask about, the helper asks.
            let allowed = || {
                tools::runs_unasked(call, &inner.enabled, inner.plain_read(call))
                    || config.watch.ask(call)
            };
            let result = if !job.may(&call.name) {
                Err(format!("a {} does not use {}", job.id(), call.name))
            } else if allowed() {
                inner.run(call)
            } else {
                Err("the user did not allow this. Do without it.".into())
            };
            let result = result.unwrap_or_else(|e| {
                config.watch.amend(|text| format!("{text} (failed: {e})"));
                format!("Error: {e}")
            });
            // One long result must not overrun the window.
            let result = cut(&result, most.saturating_sub(used) * CHARS_PER_TOKEN);
            used += count(&result);
            history.push(HistoryMsg {
                tool_call_id: Some(call.id.clone()),
                ..message(Role::Tool, &result)
            });
        }
        round += 1;
    }
}

/// Tokens a second.
fn speed(tokens: u64, took: Duration) -> f64 {
    tokens as f64 / took.as_secs_f64()
}

fn message(role: Role, content: &str) -> HistoryMsg {
    HistoryMsg {
        role,
        content: content.into(),
        parts: Vec::new(),
        tool_calls: Vec::new(),
        tool_call_id: None,
    }
}

/// The start of `text`, as much as `chars` characters hold.
pub(crate) fn cut(text: &str, chars: usize) -> String {
    match text.char_indices().nth(chars) {
        Some((at, _)) => format!("{}…", &text[..at]),
        None => text.to_string(),
    }
}

#[cfg(test)]
mod tests {
    use super::*;
    use std::io::{Read, Write};
    use std::sync::{Arc, Mutex};

    #[test]
    fn every_job_says_what_it_does_and_speed_is_by_the_second() {
        let said: std::collections::HashSet<_> = Job::ALL.iter().map(|job| job.about()).collect();
        assert_eq!(said.len(), Job::ALL.len());
        assert_eq!(speed(30, Duration::from_secs(2)), 15.);
    }

    /// A server that answers each request with the next of `replies`
    /// (server-sent events) and keeps what it was asked.
    fn serve(replies: Vec<&'static str>) -> (u16, Arc<Mutex<Vec<String>>>) {
        let listener = std::net::TcpListener::bind("127.0.0.1:0").unwrap();
        let port = listener.local_addr().unwrap().port();
        let seen = Arc::new(Mutex::new(Vec::new()));
        let kept = seen.clone();
        std::thread::spawn(move || {
            let mut replies = replies.into_iter();
            for mut stream in listener.incoming().flatten() {
                // Headers line by line, then exactly the body they announce:
                // no dependence on how the bytes were split in transit.
                let mut reader = std::io::BufReader::new(stream.try_clone().unwrap());
                let headers: Vec<String> = std::io::BufRead::lines(&mut reader)
                    .map_while(Result::ok)
                    .take_while(|line| !line.is_empty())
                    .collect();
                let length = headers
                    .iter()
                    .find_map(|line| {
                        line.to_lowercase()
                            .strip_prefix("content-length:")?
                            .trim()
                            .parse::<usize>()
                            .ok()
                    })
                    .unwrap_or(0);
                let mut body = vec![0; length];
                let _ = reader.read_exact(&mut body);
                kept.lock()
                    .unwrap()
                    .push(String::from_utf8_lossy(&body).into_owned());
                let body = replies.next().unwrap_or("data: [DONE]\n\n");
                let _ = write!(
                    stream,
                    "HTTP/1.1 200 OK\r\nContent-Type: text/event-stream\r\n\
                     Content-Length: {}\r\nConnection: close\r\n\r\n{body}",
                    body.len()
                );
            }
        });
        (port, seen)
    }

    fn seat(backend: Backend, port: u16) -> Seat {
        Seat {
            backend,
            host: "127.0.0.1".into(),
            port,
            spec: "m".into(),
        }
    }

    fn config(port: u16, window: u64) -> Config {
        Config {
            watch: Watch::default(),
            seats: vec![seat(Backend::Gpu, port)],
            pool: Pool::default(),
            windows: [("m".to_string(), window)].into(),
        }
    }

    fn context(dir: &std::path::Path, approval: tools::Approval) -> Context {
        Context {
            home: dir.into(),
            folder: dir.into(),
            enabled: Enabled {
                shell: true,
                agents: true,
                approval,
                ..Default::default()
            },
            agent: None,
        }
    }

    const ASKS_FOR_A_FILE: &str = concat!(
        r#"data: {"choices":[{"delta":{"tool_calls":[{"index":0,"id":"c1","function":{"name":"read_file","arguments":"{\"path\":\"a.txt\"}"}}]}}]}"#,
        "\n\ndata: [DONE]\n\n"
    );
    const ANSWERS: &str = concat!(
        r#"data: {"choices":[{"delta":{"content":"it says hello"}}]}"#,
        "\n\ndata: [DONE]\n\n"
    );

    #[test]
    fn a_helper_reads_a_file_and_answers_with_what_it_found() {
        let dir = tempfile::tempdir().unwrap();
        std::fs::write(dir.path().join("a.txt"), "hello").unwrap();
        let (port, seen) = serve(vec![ASKS_FOR_A_FILE, ANSWERS]);
        let context = context(dir.path(), tools::Approval::Reads);
        let answer = run(
            &config(port, 8192),
            &context,
            Job::Builder,
            "what is in a.txt",
        )
        .unwrap();
        assert_eq!(answer, "it says hello");
        let first = seen.lock().unwrap()[0].replace([' ', '\n'], "");
        assert!(first.contains(r#""reasoning_effort":"none""#), "{first}");
        assert!(first.contains(r#""tools""#), "{first}");
        let second = seen.lock().unwrap()[1].replace([' ', '\n'], "");
        assert!(second.contains("hello"), "{second}");
        assert!(second.contains(r#""tool_calls""#), "{second}");
        assert!(second.contains(r#""tool_call_id":"c1""#), "{second}");
        // A helper cannot start another.
        assert!(!second.contains(TOOL), "{second}");
    }

    /// Answer the helper's question as soon as it asks.
    fn answering(watch: &Watch, yes: bool) -> std::thread::JoinHandle<()> {
        let watch = watch.clone();
        std::thread::spawn(move || {
            let since = std::time::Instant::now();
            while watch.pending().is_none() && since.elapsed().as_secs() < 10 {}
            watch.answer(yes);
        })
    }

    #[test]
    fn a_call_that_needs_asking_waits_for_the_user() {
        let dir = tempfile::tempdir().unwrap();
        std::fs::write(dir.path().join("a.txt"), "hello").unwrap();
        for (yes, ran) in [(true, true), (false, false)] {
            let (port, seen) = serve(vec![ASKS_FOR_A_FILE, ANSWERS]);
            let context = context(dir.path(), tools::Approval::Ask);
            let config = config(port, 8192);
            let user = answering(&config.watch, yes);
            run(&config, &context, Job::Builder, "read it").unwrap();
            user.join().unwrap();
            let second = seen.lock().unwrap()[1].clone();
            assert_eq!(second.contains("hello"), ran, "{second}");
            assert_eq!(second.contains("did not allow"), !ran, "{second}");
        }
    }

    #[test]
    fn a_helper_that_asks_for_a_helper_is_turned_down() {
        const ASKS_FOR_A_HELPER: &str = concat!(
            r#"data: {"choices":[{"delta":{"tool_calls":[{"index":0,"id":"c2","function":{"name":"run_agent","arguments":"{\"task\":\"again\"}"}}]}}]}"#,
            "\n\ndata: [DONE]\n\n"
        );
        let dir = tempfile::tempdir().unwrap();
        let (port, seen) = serve(vec![ASKS_FOR_A_HELPER, ANSWERS]);
        let mut context = context(dir.path(), tools::Approval::Full);
        context.agent = Some(config(port, 8192));
        let config = config(port, 8192);
        // Off inside a helper, so it asks; even a yes finds no one to hand to.
        let user = answering(&config.watch, true);
        let answer = run(&config, &context, Job::Builder, "x").unwrap();
        user.join().unwrap();
        assert_eq!(answer, "it says hello");
        // The second request is the helper's own, not one of a helper's helper.
        let seen = seen.lock().unwrap();
        assert_eq!(seen.len(), 2);
        assert!(seen[1].contains("Error:"), "{}", seen[1]);
    }

    #[test]
    fn two_agents_work_at_the_same_time_each_on_its_own_accelerator() {
        const COUNTED: &str = concat!(
            r#"data: {"choices":[{"delta":{"content":"done"}}]}"#,
            "\n\n",
            r#"data: {"choices":[],"usage":{"prompt_tokens":3,"completion_tokens":8,"total_tokens":11}}"#,
            "\n\ndata: [DONE]\n\n"
        );
        let dir = tempfile::tempdir().unwrap();
        let context = context(dir.path(), tools::Approval::Ask);
        let (npu, npu_seen) = serve(vec![ASKS_FOR_A_FILE, COUNTED]);
        let (cpu, cpu_seen) = serve(vec![ASKS_FOR_A_FILE, COUNTED]);
        let first = Config {
            seats: vec![seat(Backend::Npu, npu), seat(Backend::Cpu, cpu)],
            ..config(npu, 8192)
        };
        let second = Config {
            watch: Watch::default(),
            ..first.clone()
        };
        assert_eq!(first.watch.at(), None);
        std::thread::scope(|scope| {
            let runs =
                [&first, &second].map(|c| scope.spawn(|| run(c, &context, Job::Builder, "x")));
            // Each waits for its own answer: both are under way at once.
            for c in [&first, &second] {
                while c.watch.pending().is_none() {}
            }
            let at = [&first, &second].map(|c| c.watch.at().unwrap().0);
            assert_ne!(at[0], at[1]);
            first.watch.answer(true);
            assert!(second.watch.pending().is_some(), "not the other's answer");
            second.watch.answer(false);
            for run in runs {
                assert_eq!(run.join().unwrap().unwrap(), "done");
            }
        });
        assert!(first.watch.at().unwrap().1.unwrap() > 0.);
        for seen in [npu_seen, cpu_seen] {
            assert_eq!(seen.lock().unwrap().len(), 2);
        }
        assert!(!first.pool.busy(Backend::Npu) && !first.pool.busy(Backend::Cpu));
    }

    #[test]
    fn a_model_stopped_half_way_is_not_taken_for_an_answer() {
        const CUT: &str = concat!(
            r#"data: {"choices":[{"delta":{"content":"The files are a.txt,"}}]}"#,
            "\n\n"
        );
        let dir = tempfile::tempdir().unwrap();
        let context = context(dir.path(), tools::Approval::Ask);
        let config = config(serve(vec![CUT]).0, 8192);
        let error = run(&config, &context, Job::Builder, "x").unwrap_err();
        assert_eq!(error, "the GPU model was stopped");
        assert!(!config.pool.busy(Backend::Gpu));
    }

    #[test]
    fn a_stricter_approval_level_holds_for_an_agent_already_at_work() {
        let dir = tempfile::tempdir().unwrap();
        let context = context(dir.path(), tools::Approval::Full);
        let config = config(serve(vec![ASKS_FOR_A_FILE, ANSWERS]).0, 8192);
        config.watch.follow_rules(&Enabled {
            approval: tools::Approval::Ask,
            ..context.enabled.clone()
        });
        let user = answering(&config.watch, false);
        run(&config, &context, Job::Builder, "read it").unwrap();
        user.join().unwrap();
        let steps = config.watch.steps();
        assert!(steps[2].text.contains("did not allow"), "{steps:?}");
    }

    /// A reply that says `text`.
    fn says(text: &str) -> &'static str {
        let piece = serde_json::json!({"choices": [{"delta": {"content": text}}]});
        Box::leak(format!("data: {piece}\n\ndata: [DONE]\n\n").into_boxed_str())
    }

    #[test]
    fn a_team_hands_the_work_on_and_the_reviewer_sends_it_back_once() {
        let dir = tempfile::tempdir().unwrap();
        let context = context(dir.path(), tools::Approval::Ask);
        let replies = [
            "a fact",
            "draft",
            "**FIX:** too short",
            "longer",
            "FIX: still",
        ];
        let (port, seen) = serve(replies.map(says).to_vec());
        let team = config(port, 8192);
        let answer = run(&team, &context, Job::Team, "write a poem").unwrap();
        assert_eq!(answer, "longer\n\n**Review:** FIX: still");
        let seen = seen.lock().unwrap();
        assert_eq!(seen.len(), 5, "sent back only once");
        for (request, has) in
            seen.iter()
                .zip(["You are a scout", "a fact", "draft", "too short", "longer"])
        {
            assert!(request.contains(has), "{has}: {request}");
            assert!(request.contains("write a poem"));
        }
        let heads = team.watch.steps().into_iter().filter(|s| s.heads);
        let heads: Vec<String> = heads.map(|s| s.text).collect();
        assert_eq!(heads[2], "Reviewer on the GPU");
        assert_eq!(heads.len(), 5);

        // A review that finds nothing wrong ends it.
        let (port, seen) = serve(["a fact", "done", "OK: it is right"].map(says).to_vec());
        let answer = run(&config(port, 8192), &context, Job::Team, "x").unwrap();
        assert_eq!(answer, "done\n\n**Review:** OK: it is right");
        assert_eq!(seen.lock().unwrap().len(), 3);
        assert!(!objects("Fixed the typo") && !objects("OK: no FIX: needed"));
    }

    #[test]
    fn every_job_takes_the_free_accelerator_that_needs_the_least_energy() {
        let dir = tempfile::tempdir().unwrap();
        let context = context(dir.path(), tools::Approval::Ask);
        for (job, busy, at) in [
            (Job::Scout, 0, Backend::Npu),
            (Job::Builder, 0, Backend::Npu),
            (Job::Reviewer, 1, Backend::Gpu),
            (Job::Builder, 2, Backend::Cpu),
        ] {
            let (port, _) = serve(vec![ANSWERS]);
            let config = Config {
                seats: Backend::AUTO.map(|b| seat(b, port)).to_vec(),
                ..config(port, 8192)
            };
            let taken = ORDER[..busy].iter().map(|b| [seat(*b, port)]);
            let _taken: Vec<_> = taken.map(|s| config.pool.claim(&s, || false)).collect();
            run(&config, &context, job, "x").unwrap();
            assert_eq!(config.watch.at().unwrap().0, at, "{job:?}");
        }
    }

    #[test]
    fn only_a_builder_writes_files() {
        const WRITES: &str = concat!(
            r#"data: {"choices":[{"delta":{"tool_calls":[{"index":0,"id":"c1","function":{"name":"write_file","arguments":"{\"path\":\"b.txt\",\"content\":\"x\"}"}}]}}]}"#,
            "\n\ndata: [DONE]\n\n"
        );
        let dir = tempfile::tempdir().unwrap();
        let context = context(dir.path(), tools::Approval::Full);
        for (job, wrote) in [
            (Job::Scout, false),
            (Job::Reviewer, false),
            (Job::Builder, true),
        ] {
            let (port, seen) = serve(vec![WRITES, ANSWERS]);
            run(&config(port, 8192), &context, job, "x").unwrap();
            assert_eq!(dir.path().join("b.txt").exists(), wrote, "{job:?}");
            let offered = seen.lock().unwrap()[0].contains("write_file");
            assert_eq!(offered, wrote, "{job:?}");
        }
    }

    #[test]
    fn a_step_shows_the_last_line_written_once_there_is_one() {
        let watch = Watch::default();
        let mut written = Written {
            text: Vec::new(),
            began: None,
            watch: &watch,
        };
        written.write_all(b"nowhere to show it").unwrap();
        assert!(watch.steps().is_empty());
        written.text.clear();
        watch.log("brain", "Thinking");
        for (piece, shown) in [("\n", "Thinking"), ("one\n", "one"), ("two", "two")] {
            written.write_all(piece.as_bytes()).unwrap();
            assert_eq!(watch.steps()[0].text, shown);
        }
    }

    #[test]
    fn a_job_is_known_by_its_name() {
        for job in Job::ALL {
            assert_eq!(Job::named(job.id()), job);
            assert!(!job.label().is_empty() && !job.about().is_empty());
        }
        assert_eq!(Job::named("poet"), Job::Builder);
    }

    #[test]
    fn an_agent_nobody_watches_any_more_stops() {
        let watched = Watched::default();
        let watch = watched.0.clone();
        assert!(!watch.stopped());
        drop(watched);
        assert!(watch.stopped());
    }

    #[test]
    fn without_a_seat_there_is_no_one_to_ask() {
        let dir = tempfile::tempdir().unwrap();
        let config = Config {
            seats: Vec::new(),
            ..config(1, 8192)
        };
        let context = context(dir.path(), tools::Approval::Ask);
        assert_eq!(
            run(&config, &context, Job::Builder, "x").unwrap_err(),
            "no model to ask"
        );
    }

    #[test]
    fn a_question_waits_for_a_slow_answer() {
        let watch = Watch::default();
        let waiting = watch.clone();
        let asked = std::thread::spawn(move || waiting.ask_for_test("read_file"));
        std::thread::sleep(std::time::Duration::from_millis(500));
        watch.answer(true);
        assert!(asked.join().unwrap());
    }

    #[test]
    fn a_window_is_full_past_four_fifths_and_the_answer_takes_a_quarter_of_it() {
        let dir = tempfile::tempdir().unwrap();
        let context = context(dir.path(), tools::Approval::Reads);
        // 5 tokens are 10 characters: 8 still fit, 9 do not.
        for (task, early) in [("8 chars.", false), ("9 chars..", true)] {
            let (port, seen) = serve(vec![ANSWERS]);
            let answer = run(&config(port, 5), &context, Job::Builder, task).unwrap();
            assert_eq!(answer.starts_with("[stopped early"), early, "{answer}");
            assert!(answer.ends_with("it…"), "{answer}");
            assert_eq!(seen.lock().unwrap()[0].contains(r#""tools""#), !early);
        }
    }

    #[test]
    fn a_stop_answers_no_to_a_waiting_question() {
        let watch = Watch::default();
        let waiting = watch.clone();
        let call = ToolCall {
            id: "c".into(),
            name: "read_file".into(),
            arguments: "{}".into(),
        };
        let asked = std::thread::spawn(move || waiting.ask(&call));
        while watch.pending().is_none() {}
        watch.stop();
        assert!(!asked.join().unwrap());
        // Nobody asked: an answer goes nowhere.
        watch.answer(true);
    }

    #[test]
    fn a_stop_between_two_rounds_ends_the_run() {
        let dir = tempfile::tempdir().unwrap();
        let (port, seen) = serve(vec![ASKS_FOR_A_FILE, ANSWERS]);
        let context = context(dir.path(), tools::Approval::Ask);
        let config = config(port, 8192);
        let watch = config.watch.clone();
        let user = std::thread::spawn(move || {
            while watch.pending().is_none() {}
            watch.stop();
        });
        let error = run(&config, &context, Job::Builder, "read it").unwrap_err();
        user.join().unwrap();
        assert_eq!(error, "stopped by the user");
        assert_eq!(seen.lock().unwrap().len(), 1, "nothing more is asked");
    }

    #[test]
    fn a_failing_tool_is_told_to_the_helper_and_a_dead_server_ends_the_run() {
        let dir = tempfile::tempdir().unwrap();
        // The file asked for is not there.
        let (port, seen) = serve(vec![ASKS_FOR_A_FILE, ANSWERS]);
        let context = context(dir.path(), tools::Approval::Auto);
        run(&config(port, 8192), &context, Job::Builder, "read it").unwrap();
        assert!(seen.lock().unwrap()[1].contains("Error:"));
        let closed = std::net::TcpListener::bind("127.0.0.1:0").unwrap();
        let port = closed.local_addr().unwrap().port();
        drop(closed);
        // One token asked of a window of two.
        let config = config(port, 2);
        assert!(run(&config, &context, Job::Builder, "x").is_err());
        let steps = config.watch.steps();
        assert!(steps.iter().any(|s| s.text.contains("50% full")));
    }

    #[test]
    fn a_full_window_ends_the_work_and_says_so() {
        let dir = tempfile::tempdir().unwrap();
        // A window of 4 tokens is full at once: the first round must answer.
        let (port, seen) = serve(vec![ANSWERS]);
        let context = context(dir.path(), tools::Approval::Reads);
        let answer = run(
            &config(port, 4),
            &context,
            Job::Builder,
            "a long enough task to fill it",
        )
        .unwrap();
        assert!(answer.starts_with("[stopped early"), "{answer}");
        let seen = seen.lock().unwrap();
        assert!(!seen[0].contains(r#""tools""#));
        assert!(!seen[0].contains("Answer now"), "it had no tools to leave");
    }

    #[test]
    fn what_it_wrote_and_read_adds_up_when_the_server_does_not_count() {
        let dir = tempfile::tempdir().unwrap();
        std::fs::write(dir.path().join("a.txt"), "x".repeat(20)).unwrap();
        let context = context(dir.path(), tools::Approval::Reads);
        // 100 tokens asked, 10 written and 10 read: far from the 800 allowed.
        let wrote = says("twenty characters ok").replace("data: [DONE]\n\n", "");
        let (port, seen) = serve(vec![(wrote + ASKS_FOR_A_FILE).leak(), ANSWERS]);
        let task = "y".repeat(200);
        let answer = run(&config(port, 1000), &context, Job::Builder, &task).unwrap();
        assert_eq!(answer, "it says hello");
        assert!(seen.lock().unwrap()[1].contains("twenty characters ok"));
    }

    #[test]
    fn a_model_that_falls_silent_is_asked_once_more_for_its_answer() {
        let dir = tempfile::tempdir().unwrap();
        std::fs::write(dir.path().join("a.txt"), "hello").unwrap();
        let context = context(dir.path(), tools::Approval::Reads);
        let (port, seen) = serve(vec![ASKS_FOR_A_FILE, says(""), ANSWERS]);
        let answer = run(&config(port, 8192), &context, Job::Scout, "x").unwrap();
        assert_eq!(answer, "it says hello");
        let seen = seen.lock().unwrap();
        assert!(seen[2].contains("Answer now") && !seen[2].contains(r#""tools""#));
        let (port, _) = serve(vec![says(""), says("")]);
        let error = run(&config(port, 8192), &context, Job::Scout, "x").unwrap_err();
        assert_eq!(error, "the model gave no answer");
    }

    #[test]
    fn a_long_result_is_cut_to_the_room_left_by_the_servers_count() {
        let dir = tempfile::tempdir().unwrap();
        std::fs::write(dir.path().join("a.txt"), "x".repeat(5000)).unwrap();
        let counted = ASKS_FOR_A_FILE.replace(
            "data: [DONE]",
            "data: {\"choices\":[],\"usage\":{\"prompt_tokens\":690,\"completion_tokens\":10,\
             \"total_tokens\":700}}\n\ndata: [DONE]",
        );
        let (port, seen) = serve(vec![counted.leak(), ANSWERS]);
        let context = context(dir.path(), tools::Approval::Reads);
        run(&config(port, 1000), &context, Job::Builder, "read it").unwrap();
        // 800 of the 1,000 may fill up, 700 are taken: 100 tokens are left.
        let sent = &seen.lock().unwrap()[1];
        assert!(sent.contains(&"x".repeat(150)), "{sent}");
        assert!(!sent.contains(&"x".repeat(201)), "{sent}");
    }

    #[test]
    fn with_no_room_left_it_is_told_to_answer() {
        let dir = tempfile::tempdir().unwrap();
        std::fs::write(dir.path().join("a.txt"), "hello").unwrap();
        let counted = ASKS_FOR_A_FILE.replace(
            "data: [DONE]",
            "data: {\"choices\":[],\"usage\":{\"prompt_tokens\":890,\"completion_tokens\":10,\
             \"total_tokens\":900}}\n\ndata: [DONE]",
        );
        let (port, seen) = serve(vec![counted.leak(), ANSWERS]);
        let context = context(dir.path(), tools::Approval::Reads);
        let answer = run(&config(port, 1000), &context, Job::Builder, "read it").unwrap();
        assert!(answer.starts_with("[stopped early"), "{answer}");
        let sent = &seen.lock().unwrap()[1];
        assert!(
            sent.contains("Answer now") && !sent.contains(r#""tools""#),
            "{sent}"
        );
    }

    #[test]
    fn the_watch_shows_the_steps_and_a_stop_ends_the_run() {
        let dir = tempfile::tempdir().unwrap();
        std::fs::write(dir.path().join("a.txt"), "hello").unwrap();
        let (port, _) = serve(vec![ASKS_FOR_A_FILE, ANSWERS]);
        let context = context(dir.path(), tools::Approval::Reads);
        let config = config(port, 8192);
        run(&config, &context, Job::Builder, "read it").unwrap();
        let steps = config.watch.steps();
        let said: Vec<&str> = steps.iter().map(|s| s.text.as_str()).collect();
        assert_eq!(
            said,
            [
                "Builder on the GPU",
                "Thinking · window 0% full",
                "Read a.txt",
                // What it writes takes the place of "Thinking".
                "it says hello",
            ]
        );
        assert!(steps[0].heads && !steps[1].heads);
        assert!(steps.iter().all(|s| s.took.is_some()), "{steps:?}");
        assert!(config.watch.time().unwrap() >= steps[3].took.unwrap());
        assert_eq!(Watch::default().time(), None);
        config.watch.stop();
        assert_eq!(
            run(&config, &context, Job::Builder, "x").unwrap_err(),
            "stopped by the user"
        );
    }

    #[test]
    fn the_answer_is_cut_to_a_share_of_the_window() {
        assert_eq!(cut("abcdef", 3), "abc…");
        assert_eq!(cut("abc", 3), "abc");
    }
}
