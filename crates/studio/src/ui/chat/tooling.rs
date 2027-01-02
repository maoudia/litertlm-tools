//! The chat's tools: the Search, Tools and Skills switches, the cards of what
//! the model asks to run, and the loop that hands results back to it.

use std::collections::HashSet;
use std::rc::Rc;

use gpui::{Context, SharedString, div, prelude::*};
use lmkit_core::openai::ToolCall;
use serde_json::Value;

use super::{
    ChatView, Menu, Previews, Thinking, Turn, Written, block_id, code_block, menu_hint, menu_panel,
    menu_title, state_dir_of,
};
use crate::agent::{Watch, Watched};
use crate::chat_state::{Call, Role};
use crate::engine::{Backend, split_spec};
use crate::lanes::{self, Seat};
use crate::mcp;
use crate::skills;
use crate::tools::{self, Approval, Enabled, MAX_ROUNDS};
use crate::ui::theme::{INNER, PANEL, Theme};
use crate::ui::widgets::{self, Kind};

pub(super) fn brief(text: &str, chars: usize) -> String {
    match text.char_indices().nth(chars) {
        Some((at, _)) => format!("{}…", &text[..at]),
        None => text.to_string(),
    }
}

/// An HTML file a call has written, and its text.
fn written_page(c: &Call) -> Option<(Written, String)> {
    let done = c.result.as_deref()?;
    if c.call.name != "write_file" || done == REFUSED || done.starts_with("Error:") {
        return None;
    }
    let args: Value = serde_json::from_str(&c.call.arguments).ok()?;
    let path = args["path"].as_str()?;
    let lower = path.to_ascii_lowercase();
    if !(lower.ends_with(".html") || lower.ends_with(".htm")) {
        return None;
    }
    // The result says where the file went, the folder of the time included.
    let full = done.split_once(" bytes to ").map_or(path, |(_, full)| full);
    let file = Written {
        name: path.to_string(),
        path: full.into(),
    };
    Some((file, args["content"].as_str()?.to_string()))
}

/// What a call asks for, whole: the words searched, the page or the command,
/// without
/// the JSON around them. Anything else is shown as sent, since it is approved
/// from what is shown.
pub(super) fn asked(name: &str, arguments: &str) -> String {
    let key = match name {
        "web_search" => "query",
        "web_fetch" => "url",
        // The only thing they read, so nothing that runs is left out.
        "run_command" | "terminal_run" => "command",
        _ => return arguments.to_string(),
    };
    serde_json::from_str::<serde_json::Value>(arguments)
        .ok()
        .and_then(|value| value[key].as_str().map(str::to_string))
        .unwrap_or_else(|| arguments.to_string())
}

/// Where a call stands.
fn status(c: &Call, asking: bool) -> &'static str {
    match &c.result {
        Some(r) if r == REFUSED => "refused",
        Some(r) if r.starts_with("Error:") => "failed",
        Some(_) => "done",
        None if c.running => "running…",
        None if asking => "wants to run",
        None => "not run",
    }
}

/// The status in words. What went well needs none, and what runs has the
/// spinner.
fn word(status: &'static str) -> Option<&'static str> {
    (!["done", "running…"].contains(&status)).then_some(status)
}

/// The tool `name`, with the machine a shell command would reach.
fn on_machine(name: &str, machine: Option<&str>) -> String {
    match machine {
        Some(machine) if name == super::terminal::TOOL => format!("{name} on {machine}"),
        _ => name.to_string(),
    }
}

/// What "Always allow" would cover: this exact command, writes to this one
/// file, or else the tool. A terminal command is tied to `machine`, the one
/// its terminal is on.
fn grant(call: &ToolCall, machine: Option<&str>) -> Option<(String, String)> {
    let what = match call.name.as_str() {
        super::terminal::TOOL => format!("{}\n{}", machine?, call.arguments),
        "run_command" => call.arguments.clone(),
        // No path to tie it to: nothing to remember.
        "write_file" => serde_json::from_str::<serde_json::Value>(&call.arguments).ok()?["path"]
            .as_str()?
            .to_string(),
        _ => String::new(),
    };
    Some((call.name.clone(), what))
}

/// The same, in words.
fn covers(name: &str) -> &'static str {
    match name {
        "run_command" => "this exact command",
        super::terminal::TOOL => "this exact command on this machine",
        "write_file" => "writing this file",
        _ => "this tool",
    }
}

/// How a chat-bar switch looks with `n` things on.
fn lit(n: usize) -> Kind {
    if n == 0 { Kind::Plain } else { Kind::Tinted }
}

/// The number on such a switch: nothing says "none".
fn digits(n: usize) -> String {
    match n {
        0 => String::new(),
        n => n.to_string(),
    }
}

/// What the model is told when the user says no.
const REFUSED: &str = "The user refused this call.";

/// Skills listed while a `/` is typed; typing on narrows them.
const SLASH_ROWS: usize = 6;

impl ChatView {
    /// Where the user's files, skills and server settings are.
    pub fn set_home(&mut self, home: std::path::PathBuf, cx: &mut Context<Self>) {
        self.home = Some(home);
        self.look_around(cx);
    }

    /// Find the skills and MCP servers installed right now.
    pub(in crate::ui) fn look_around(&mut self, cx: &mut Context<Self>) {
        let Some(home) = self.home.clone() else {
            return;
        };
        let folder = self.folder().unwrap_or(home.clone());
        let task = cx.background_spawn(async move {
            (
                skills::find_in(&home, &folder),
                mcp::installed(&home),
                mcp::importable(&home),
            )
        });
        cx.spawn(async move |this, cx| {
            let (skills, servers, importable) = task.await;
            let _ = this.update(cx, |view, cx| {
                view.skills = skills;
                view.servers = servers;
                view.importable = importable;
                for name in view.enabled.mcp.clone() {
                    view.connect(&name, cx);
                }
                cx.notify();
            });
        })
        .detach();
    }

    pub(super) fn keep(&mut self, cx: &mut Context<Self>) {
        if let Some(Err(e)) = state_dir_of(&self.cmds).map(|dir| self.enabled.save(&dir)) {
            self.state.error = Some(format!("could not save the tool settings: {e}"));
        }
        let away = self.away.iter().flat_map(|chat| chat.helpers.values());
        let here = self.helpers.values().chain(self.agents.working());
        for watched in here.chain(away) {
            watched.0.follow_rules(&self.enabled);
        }
        cx.notify();
    }

    /// Start an enabled MCP server and learn its tools.
    pub(super) fn connect(&mut self, name: &str, cx: &mut Context<Self>) {
        let Some(server) = self.servers.iter().find(|s| s.name == name).cloned() else {
            return;
        };
        if self.hub.count(name).is_some() || !self.connecting.insert(name.to_string()) {
            return;
        }
        self.mcp_errors.remove(name);
        let hub = self.hub.clone();
        let task = cx.background_spawn(async move { (hub.connect(&server), server.name) });
        cx.spawn(async move |this, cx| {
            let (result, name) = task.await;
            let _ = this.update(cx, |view, cx| {
                view.connecting.remove(&name);
                if let Err(e) = result {
                    view.mcp_errors.insert(name.clone(), e);
                }
                // Switched off while it was starting.
                if !view.enabled.mcp.contains(&name) {
                    view.hub.disconnect(&name);
                }
                cx.notify();
            });
        })
        .detach();
    }

    #[cfg(all(test, unix))]
    pub(in crate::ui) fn has_importable(&self) -> bool {
        !self.importable.is_empty()
    }

    /// Drop what was chosen about a server that is gone.
    pub(super) fn forget_server(&mut self, name: &str, cx: &mut Context<Self>) {
        self.hub.disconnect(name);
        self.mcp_errors.remove(name);
        self.enabled.mcp.retain(|n| n != name);
        self.keep(cx);
    }

    /// The added servers that are switched on.
    fn servers_on(&self) -> usize {
        let on = |s: &&mcp::Server| self.enabled.mcp.contains(&s.name);
        self.servers.iter().filter(on).count()
    }

    /// Starting, the number of tools, or why it failed.
    pub(super) fn server_state(&self, name: &str) -> String {
        if self.connecting.contains(name) {
            " · starting…".to_string()
        } else if let Some(e) = self.mcp_errors.get(name) {
            format!(" · {e}")
        } else {
            self.hub
                .count(name)
                .map_or_else(String::new, |n| format!(" · {n} tools"))
        }
    }

    pub(super) fn toggle_server(&mut self, name: &str, cx: &mut Context<Self>) {
        Enabled::flip(&mut self.enabled.mcp, name);
        if self.enabled.mcp.iter().any(|n| n == name) {
            self.connect(name, cx);
        } else {
            self.hub.disconnect(name);
            self.mcp_errors.remove(name);
        }
        self.keep(cx);
    }

    /// Whether the loaded model is known not to call tools.
    fn model_lacks_tools(&self, cx: &gpui::App) -> bool {
        self.model_info(cx).is_some_and(|info| !info.tools)
    }

    /// The tool definitions to offer with the next request.
    pub(super) fn offered(&self, cx: &gpui::App) -> Vec<serde_json::Value> {
        if self.model_lacks_tools(cx) {
            return Vec::new();
        }
        let mut offered = tools::builtin(&self.enabled);
        offered.extend(self.hub.definitions(&self.enabled.mcp));
        offered.extend(self.terminal_tool());
        offered
    }

    /// What the system prompt says about the enabled skills.
    pub(super) fn skill_catalog(&self) -> Option<String> {
        let on: Vec<&skills::Skill> = self
            .skills
            .iter()
            .filter(|s| self.enabled.skills.contains(&s.name))
            .collect();
        skills::catalog(&on)
    }

    /// The skill called last in the conversation, `prompt` included: it holds
    /// until another is called.
    pub(super) fn called_skill<'a>(
        &self,
        prompt: &'a str,
        sent: &'a [crate::chat_state::ChatMsg],
    ) -> Option<skills::Skill> {
        let earlier = sent
            .iter()
            .rev()
            .filter(|m| m.role == crate::chat_state::Role::User);
        std::iter::once(prompt)
            .chain(earlier.map(|m| m.content.as_str()))
            .find_map(|text| skills::called(&self.skills, text))
            .cloned()
    }

    /// The skills the `/` being typed can still name, above the composer.
    pub(super) fn slash_list(&self, theme: &Theme, cx: &mut Context<Self>) -> Option<gpui::Div> {
        let typed = self.input.read(cx).content().to_string();
        let found = skills::starting(&self.skills, &typed);
        let rows: Vec<_> = found
            .iter()
            .take(SLASH_ROWS)
            .map(|skill| {
                let name = skill.name.clone();
                let about: String = skill.description.chars().take(70).collect();
                div().flex().child(widgets::button(
                    format!("slash-{name}"),
                    None,
                    format!("/{name}  {about}"),
                    Kind::Plain,
                    false,
                    theme,
                    cx.listener(move |view, _: &gpui::ClickEvent, _w, cx| {
                        view.fill_slash(&name, cx)
                    }),
                ))
            })
            .collect();
        (!rows.is_empty()).then(|| div().flex().flex_col().gap_1().children(rows))
    }

    fn fill_slash(&mut self, name: &str, cx: &mut Context<Self>) {
        let whole = format!("/{name} ");
        self.input
            .update(cx, |input, cx| input.set_content(&whole, cx));
    }

    /// Tab takes the first skill on the list.
    pub(super) fn complete_slash(&mut self, cx: &mut Context<Self>) {
        let typed = self.input.read(cx).content().to_string();
        if let Some(name) = skills::starting(&self.skills, &typed)
            .first()
            .map(|s| s.name.clone())
        {
            self.fill_slash(&name, cx);
        }
    }

    /// Run what may run by itself; once every call has its result, give them
    /// to the model.
    pub(super) fn advance(&mut self, cx: &mut Context<Self>) {
        if self.state.busy || self.sending {
            return;
        }
        let Some(reply) = self.state.msgs.last().filter(|m| !m.calls.is_empty()) else {
            return;
        };
        if reply.calls.iter().all(|c| c.result.is_some()) {
            if self.rounds >= MAX_ROUNDS {
                self.notice = Some(format!("Stopped after {MAX_ROUNDS} rounds of tool calls."));
                cx.notify();
                return;
            }
            self.rounds += 1;
            self.start(String::new(), Turn::Resume, cx);
            return;
        }
        // A tool switched off since it was allowed does not run by itself.
        let offered = self.offered(cx);
        let granted = |call: &ToolCall| {
            grant(call, self.machine()).is_some_and(|g| self.allowed.contains(&g))
                && offered
                    .iter()
                    .any(|t| t["function"]["name"] == call.name.as_str())
        };
        let context = self.tool_context();
        let free: Vec<String> = reply
            .calls
            .iter()
            // Out of sight, nothing is typed into the terminal.
            .filter(|c| !self.behind || c.call.name != super::terminal::TOOL)
            .filter(|c| {
                let read_only = self.hub.read_only(&c.call.name, &self.enabled.mcp)
                    || context.plain_read(&c.call);
                tools::runs_unasked(&c.call, &self.enabled, read_only) || granted(&c.call)
            })
            .map(|c| c.call.id.clone())
            .collect();
        // Those under way or done are left alone there.
        for id in free {
            self.run_call(&id, cx);
        }
    }

    /// The accelerator the chat's own model is on, and its spec.
    pub(super) fn chat_on(&self, cx: &gpui::App) -> Option<(Backend, String)> {
        let spec = crate::ui::active_model(cx)?;
        Some((split_spec(&spec).1.unwrap_or(Backend::Gpu), spec))
    }

    /// Where agents can work now: the lanes that run, and the chat's own model.
    pub(super) fn seats(&self, cx: &gpui::App) -> Vec<Seat> {
        let chat = self.cmds.as_ref().ok().and_then(|c| {
            let (host, port) = c.addr().ok()?;
            let (backend, spec) = self.chat_on(cx)?;
            Some(Seat {
                backend,
                host,
                port,
                spec,
            })
        });
        let taken = chat.as_ref().map(|seat| seat.backend);
        let lanes = self.server(cx).map(|main| lanes::all(&main));
        lanes
            .into_iter()
            .flatten()
            // One model an accelerator: the chat's comes first.
            .filter(|lane| Some(lane.backend) != taken)
            .filter_map(|lane| lane.seat())
            .chain(chat)
            .collect()
    }

    /// The main server's commands, which the lanes are made from.
    pub(super) fn server(&self, cx: &gpui::App) -> Option<crate::ServerCmds> {
        self.library.as_ref()?.read(cx).server().ok()
    }

    pub(super) fn agent_config(&self, watch: Watch, cx: &gpui::App) -> crate::agent::Config {
        let seats = self.seats(cx);
        // Each model has its own window, not that of the chat's.
        let window = |seat: &Seat| Some((seat.spec.clone(), self.window(&seat.spec, cx)?));
        let windows = seats.iter().filter_map(window).collect();
        crate::agent::Config {
            watch,
            seats,
            pool: self.pool.clone(),
            windows,
        }
    }

    pub(super) fn tool_context(&self) -> tools::Context {
        tools::Context {
            agent: None,
            home: self.home.clone().unwrap_or_else(|| ".".into()),
            folder: self.folder().unwrap_or_else(|| ".".into()),
            enabled: self.enabled.clone(),
        }
    }

    fn call_mut(&mut self, id: &str) -> Option<&mut Call> {
        self.state
            .msgs
            .last_mut()?
            .calls
            .iter_mut()
            .find(|c| c.call.id == id)
    }

    /// Whether a tool is at work.
    pub(super) fn running(&self) -> bool {
        self.state
            .msgs
            .last()
            .is_some_and(|m| m.calls.iter().any(|c| c.running))
    }

    /// Whether the newest question is still being worked on.
    pub(super) fn at_work(&self) -> bool {
        self.state.busy || self.sending || self.running()
    }

    /// Stop the clock of the newest question once nothing more comes.
    pub(super) fn clock_out(&mut self) {
        if self.at_work() || self.state.unanswered() {
            return;
        }
        for (began, took) in self.work.values_mut() {
            took.get_or_insert(began.elapsed());
        }
    }

    /// Under question `at`: how long the work on it takes, and the way to put
    /// its steps away. Nothing for a plain answer.
    pub(super) fn work_line(
        &self,
        at: usize,
        theme: &Theme,
        cx: &mut Context<Self>,
    ) -> Option<gpui::AnyElement> {
        let after = &self.state.msgs[at + 1..];
        let end = after.iter().position(|m| m.role == Role::User);
        let steps: usize = after[..end.unwrap_or(after.len())]
            .iter()
            .map(|m| m.calls.len())
            .sum();
        let live = end.is_none() && self.at_work();
        if steps == 0 && !live {
            return None;
        }
        let (began, took) = self.work.get(&at).copied().unzip();
        let time = if live {
            began.map(|b| b.elapsed())
        } else {
            took.flatten()
        };
        let time = time.map(super::agents::took).unwrap_or_default();
        let counted = super::agents::counted(steps);
        let text = if live {
            format!("Working for {time}")
        } else if end.is_none() && self.state.unanswered() {
            "Waiting for your OK".into()
        } else if time.is_empty() {
            counted
        } else {
            format!("Worked for {time} · {counted}")
        };
        let word = text.split(' ').next().unwrap_or_default().to_string();
        let mark = if self.folded.contains(&at) {
            "▸"
        } else {
            "▾"
        };
        Some(
            div()
                .id(("work", at))
                .debug_selector(move || format!("work-{at}"))
                .mt_3()
                .pb_2()
                .w_full()
                .flex()
                .gap_2()
                .border_b_1()
                .border_color(theme.border)
                .text_sm()
                .text_color(theme.muted)
                .cursor_pointer()
                .children(widgets::mark(true, format!("work-{at}-{word}")))
                .child(text)
                .child(mark)
                .on_click(cx.listener(move |view, _: &gpui::ClickEvent, _w, cx| {
                    if !view.folded.remove(&at) {
                        view.folded.insert(at);
                    }
                    cx.notify();
                }))
                .into_any_element(),
        )
    }

    /// Whether reply `at` is a step of work that was put away. The last reply
    /// of an exchange always shows: it has the answer, or a question.
    pub(super) fn put_away(&self, at: usize) -> bool {
        let msgs = &self.state.msgs;
        let asked = msgs[..at].iter().rposition(|m| m.role == Role::User);
        let last = msgs.get(at + 1).is_none_or(|m| m.role == Role::User);
        msgs[at].role == Role::Assistant && !last && asked.is_some_and(|q| self.folded.contains(&q))
    }

    /// The accelerator the next reply waits for, while others have it.
    pub(super) fn queued(&self) -> Option<Backend> {
        let spec = self.own.model.as_deref().unwrap_or_default();
        let backend = split_spec(spec).1.unwrap_or(Backend::Gpu);
        (self.sending && self.pool.busy(backend)).then_some(backend)
    }

    /// At the end of the chat: what it waits for now.
    pub(super) fn waits_for(&self) -> Option<String> {
        if let Some(backend) = self.queued() {
            return Some(format!("Waiting for the {}…", backend.label()));
        }
        let last = self.state.msgs.last()?;
        let agents = |c: &&Call| c.running && c.call.name == crate::agent::TOOL;
        match last.calls.iter().filter(agents).count() {
            0 => {}
            1 => return Some("Waiting on an agent…".into()),
            n => return Some(format!("Waiting on {n} agents…")),
        }
        // Results are in, and the model has said nothing about them yet.
        let quiet = last.role == Role::User
            || (!last.calls.is_empty() && last.calls.iter().all(|c| c.result.is_some()));
        (quiet && (self.state.busy || self.sending)).then(|| "Thinking…".into())
    }

    /// A question leaves or its answer comes: nothing else is asked meanwhile.
    pub(super) fn writing(&self) -> bool {
        self.state.busy || self.sending
    }

    /// The user allowed call `id`, or it needs no asking.
    pub(super) fn run_call(&mut self, id: &str, cx: &mut Context<Self>) {
        let Some(call) = self.call_mut(id).filter(|c| c.waits()) else {
            return;
        };
        call.running = true;
        let call: ToolCall = call.call.clone();
        if call.name == super::terminal::TOOL {
            self.run_in_terminal(id.to_string(), call, cx);
            cx.notify();
            return;
        }
        self.follow(cx);
        let hub = self.hub.clone();
        let mut context = self.tool_context();
        if call.name == crate::agent::TOOL {
            // A watch of its own: several agents work at the same time.
            let watch = Watch::default();
            self.helpers.insert(id.to_string(), Watched(watch.clone()));
            context.agent = Some(self.agent_config(watch, cx));
        }
        let (key, id) = (self.own.key, id.to_string());
        let agent = context.agent.is_some();
        let work = move || {
            hub.call(&call.name, &context.enabled.mcp, &call.arguments)
                .unwrap_or_else(|| context.run(&call))
                .unwrap_or_else(|e| format!("Error: {e}"))
        };
        let task = if agent {
            super::agents::apart(work, cx)
        } else {
            cx.background_spawn(async move { work() })
        };
        cx.spawn(async move |this, cx| {
            let result = task.await;
            let _ = this.update(cx, |view, cx| {
                view.within(key, cx, |view, cx| view.answer(&id, result, cx))
            });
        })
        .detach();
        cx.notify();
    }

    /// Record what came of call `id` and carry on.
    pub(super) fn answer(&mut self, id: &str, result: String, cx: &mut Context<Self>) {
        // The chat may have moved on while the tool ran.
        let Some(call) = self.call_mut(id) else {
            return;
        };
        call.running = false;
        call.result = Some(result);
        self.autosave(cx);
        self.advance(cx);
        self.clock_out();
        cx.notify();
    }

    /// The name of the open terminal's machine.
    fn machine(&self) -> Option<&str> {
        self.session.as_ref().map(|s| s.name.as_str())
    }

    /// Allow call `id`, and from now on what it asks for.
    fn always_allow(&mut self, id: &str, cx: &mut Context<Self>) {
        let machine = self.machine().map(str::to_string);
        let granted = self
            .call_mut(id)
            .and_then(|c| grant(&c.call, machine.as_deref()));
        self.allowed.extend(granted);
        self.run_call(id, cx);
    }

    pub(super) fn refuse_call(&mut self, id: &str, cx: &mut Context<Self>) {
        if self.call_mut(id).is_some_and(|c| c.waits()) {
            self.answer(id, REFUSED.into(), cx);
        }
    }

    /// The cards of the calls of message `at`.
    pub(super) fn call_cards(
        &self,
        at: usize,
        flipped: &Rc<HashSet<usize>>,
        theme: &Theme,
        cx: &mut Context<Self>,
    ) -> Vec<gpui::AnyElement> {
        // A page written in the last exchange shows at once.
        let previews = Previews {
            view: cx.weak_entity(),
            newest: !self.state.busy && self.state.msgs[at..].iter().all(|m| m.role != Role::User),
            flipped: flipped.clone(),
            covered: self.menu.is_some(),
        };
        // Only the newest reply's calls can still be answered.
        let newest = at + 1 == self.state.msgs.len();
        let waiting = newest && !self.state.busy;
        self.state.msgs[at]
            .calls
            .iter()
            .enumerate()
            .flat_map(|(i, c)| {
                let asking = waiting && c.waits();
                let status = status(c, asking);
                let id = c.call.id.clone();
                let refuse = id.clone();
                let (icon, phrase) = tools::phrase(&c.call);
                let strong = asking || c.call.name == crate::agent::TOOL;
                let watch = self.helpers.get(&c.call.id);
                let time = watch.and_then(|w| w.0.time()).map(super::agents::took);
                let page = written_page(c).map(|(file, html)| {
                    // Block ids no reply reaches.
                    let id = block_id(at, 900 + i);
                    code_block(id, "html", html, Some(previews.clone()), Some(file), theme)
                        .into_any_element()
                });
                let card = div()
                    .debug_selector(move || format!("call-{at}-{i}"))
                    .flex()
                    .flex_col()
                    .gap_2()
                    // A line of the work done, or a card for what waits.
                    .when(asking, |this| {
                        this.px_3()
                            .py_2()
                            .rounded(PANEL)
                            .border_1()
                            .border_color(theme.border)
                            .bg(theme.card)
                    })
                    .child(
                        widgets::activity(
                            icon,
                            if asking {
                                on_machine(&c.call.name, self.machine())
                            } else {
                                phrase
                            },
                            strong,
                            theme,
                        )
                        .children(widgets::mark(strong, format!("on:call-{at}-{i}")))
                        .id(format!("call-open-{at}-{i}"))
                        .debug_selector(move || format!("call-open-{at}-{i}"))
                        .cursor_pointer()
                        .rounded(INNER)
                        .hover(|s| s.bg(theme.hover))
                        .children(time.map(|t| div().text_xs().text_color(theme.muted).child(t)))
                        .child(
                            div()
                                .debug_selector(move || format!("status-{at}-{i}-{status}"))
                                .text_xs()
                                .text_color(match status {
                                    "wants to run" => theme.warn,
                                    "failed" => theme.danger,
                                    _ => theme.muted,
                                })
                                .children(word(status)),
                        )
                        .children(
                            c.running
                                .then(|| widgets::spinner(format!("call-live-{at}-{i}"), theme)),
                        )
                        .on_click(cx.listener(
                            move |view, _: &gpui::ClickEvent, _w, cx| view.open_call(at, i, cx),
                        )),
                    )
                    .children(watch.map(|watch| {
                        let key = format!("{at}-{i}");
                        if c.running {
                            self.agent_at_work(&watch.0, &key, theme, cx)
                        } else {
                            super::agents::steps_part(&watch.0, &key, theme)
                        }
                    }))
                    // Everything that would run is shown before it is allowed.
                    .when(asking, |this| {
                        this.child(
                            div()
                                .px_2()
                                .py_1p5()
                                .rounded(INNER)
                                .bg(theme.bg)
                                .font_family("Menlo")
                                .text_xs()
                                .child(asked(&c.call.name, &c.call.arguments)),
                        )
                    })
                    .when(asking, |this| {
                        let grantable = grant(&c.call, self.machine()).is_some();
                        let (once, always) = (id.clone(), id);
                        this.children(grantable.then(|| {
                            div().text_xs().text_color(theme.muted).child(format!(
                                "Always allow covers {}, until the app restarts.",
                                covers(&c.call.name)
                            ))
                        }))
                        .child(
                            div()
                                .flex()
                                .flex_wrap()
                                .justify_end()
                                .gap_2()
                                .child(widgets::button(
                                    format!("call-deny-{at}-{i}"),
                                    None,
                                    "Deny",
                                    Kind::Plain,
                                    false,
                                    theme,
                                    cx.listener(move |view, _: &gpui::ClickEvent, _w, cx| {
                                        view.refuse_call(&refuse, cx)
                                    }),
                                ))
                                .child(widgets::button(
                                    format!("call-allow-{at}-{i}"),
                                    None,
                                    "Allow once",
                                    if grantable {
                                        Kind::Plain
                                    } else {
                                        Kind::Primary
                                    },
                                    false,
                                    theme,
                                    cx.listener(move |view, _: &gpui::ClickEvent, _w, cx| {
                                        view.run_call(&once, cx)
                                    }),
                                ))
                                .children(grantable.then(|| {
                                    widgets::button(
                                        format!("call-always-{at}-{i}"),
                                        None,
                                        "Always allow",
                                        Kind::Primary,
                                        false,
                                        theme,
                                        cx.listener(move |view, _: &gpui::ClickEvent, _w, cx| {
                                            view.always_allow(&always, cx)
                                        }),
                                    )
                                })),
                        )
                    })
                    .into_any_element();
                std::iter::once(card).chain(page)
            })
            .collect()
    }

    /// A row that switches something on or off.
    fn switch_row(
        &self,
        id: String,
        (mark, name, detail): (Option<&'static str>, String, String),
        on: bool,
        theme: &Theme,
        cx: &mut Context<Self>,
        flip: impl Fn(&mut Self, &mut Context<Self>) + 'static,
    ) -> gpui::AnyElement {
        let selector = id.clone();
        div()
            .id(SharedString::from(id.clone()))
            .debug_selector(move || selector.clone())
            .flex()
            .items_center()
            .gap_2()
            .px_2()
            .py_1()
            .rounded(INNER)
            .cursor_pointer()
            .hover(|s| s.bg(theme.hover))
            .when(on, |this| this.bg(theme.accent_soft))
            .children(widgets::mark(on, format!("on:{id}")))
            .children(mark.map(|name| widgets::icon(name, 16., theme.fg)))
            .child(
                div()
                    .flex_1()
                    .min_w_0()
                    .child(div().text_sm().truncate().child(name))
                    .child(
                        div()
                            .text_xs()
                            .truncate()
                            .text_color(theme.muted)
                            .child(detail),
                    ),
            )
            .child(widgets::switch(format!("switch-{id}"), on, theme))
            .on_click(cx.listener(move |view, _: &gpui::ClickEvent, _w, cx| flip(view, cx)))
            .into_any_element()
    }

    /// Said for as long as nothing waits for an OK, with the way out.
    pub(super) fn danger_line(&self, theme: &Theme, cx: &mut Context<Self>) -> Option<gpui::Div> {
        (self.enabled.approval == Approval::Full).then(|| {
            div()
                .debug_selector(|| "full-auto".to_string())
                .flex()
                .items_center()
                .gap_2()
                .px_3()
                .py_1()
                .rounded(INNER)
                .bg(theme.danger_bg)
                .text_xs()
                .text_color(theme.danger)
                .child(
                    div()
                        .flex_1()
                        .child("Full auto: the model runs any command without asking you."),
                )
                .child(widgets::button(
                    "full-auto-off",
                    None,
                    "Turn off",
                    Kind::Danger,
                    false,
                    theme,
                    cx.listener(|view, _: &gpui::ClickEvent, _w, cx| {
                        view.enabled.approval = Approval::Ask;
                        view.keep(cx);
                    }),
                ))
        })
    }

    pub(super) fn tools_menu(&self, theme: &Theme, cx: &mut Context<Self>) -> gpui::Div {
        let approval = self.enabled.approval;
        let levels = Approval::EACH.map(|level| {
            widgets::segment(
                format!("approval-{}", level.label()),
                "",
                level.label(),
                approval == level,
                theme,
                cx.listener(move |view, _: &gpui::ClickEvent, _w, cx| {
                    view.enabled.approval = level;
                    // Choosing a level takes back what was allowed for good.
                    view.allowed.clear();
                    view.keep(cx);
                    view.advance(cx);
                }),
            )
        });
        let mut panel = menu_panel(theme)
            .child(menu_title("Tools", theme, cx))
            .child(
                div()
                    .flex()
                    .gap_2()
                    .px_2()
                    .items_center()
                    .child(div().text_xs().child("Approval"))
                    .child(widgets::segmented(theme).children(levels)),
            )
            .child(
                div()
                    .px_2()
                    .text_xs()
                    .text_color(match approval {
                        Approval::Full => theme.danger,
                        Approval::Auto => theme.warn,
                        _ => theme.muted,
                    })
                    .child(approval.explain()),
            );
        if self.model_lacks_tools(cx) {
            panel = panel.child(menu_hint("The loaded model cannot call tools.", theme));
        }
        let shell = self.switch_row(
            "tool-shell".into(),
            (
                None,
                "Files and shell".into(),
                "Run commands, read and write files".into(),
            ),
            self.enabled.shell,
            theme,
            cx,
            |view, cx| {
                view.enabled.shell = !view.enabled.shell;
                view.keep(cx);
            },
        );
        let agents = self.switch_row(
            "tool-agents".into(),
            (
                None,
                "Agents".into(),
                "Hand big tasks to agents, side by side on free accelerators".into(),
            ),
            self.enabled.agents,
            theme,
            cx,
            |view, cx| {
                view.enabled.agents = !view.enabled.agents;
                view.keep(cx);
            },
        );
        panel = panel.child(shell).child(agents).child(
            div()
                .px_2()
                .text_xs()
                .text_color(theme.muted)
                .child("MCP servers"),
        );
        self.server_rows(panel, theme, cx)
    }

    /// The MCP servers alone, from the chat bar.
    pub(super) fn mcp_menu(&self, theme: &Theme, cx: &mut Context<Self>) -> gpui::Div {
        let mut panel = menu_panel(theme).child(menu_title("MCP servers", theme, cx));
        if self.model_lacks_tools(cx) {
            panel = panel.child(menu_hint("The loaded model cannot call tools.", theme));
        }
        self.server_rows(panel, theme, cx)
    }

    fn server_rows(&self, panel: gpui::Div, theme: &Theme, cx: &mut Context<Self>) -> gpui::Div {
        let servers: Vec<_> = self
            .servers
            .iter()
            .map(|server| {
                let name = server.name.clone();
                let on = self.enabled.mcp.contains(&name);
                let state = self.server_state(&name);
                self.switch_row(
                    format!("mcp-{name}"),
                    (
                        Some(server.icon()),
                        format!("{name}{state}"),
                        server.target(),
                    ),
                    on,
                    theme,
                    cx,
                    move |view, cx| view.toggle_server(&name, cx),
                )
            })
            .collect();
        let mut panel = panel.children(servers);
        if self.servers.is_empty() {
            panel = panel.child(menu_hint("No server added yet.", theme));
        }
        if !self.importable.is_empty() {
            let more = format!("{} more set up in other apps.", self.importable.len());
            panel = panel
                .child(menu_hint(more, theme).children(widgets::mark(true, "mcp-more".into())));
        }
        panel.child(div().flex().px_2().child(widgets::button(
            "mcp-manage",
            Some("sliders"),
            "Manage servers",
            Kind::Plain,
            false,
            theme,
            cx.listener(|view, _: &gpui::ClickEvent, window, cx| {
                view.menu = None;
                window.dispatch_action(Box::new(crate::ui::ManageServers), cx);
                cx.notify();
            }),
        )))
    }

    pub(super) fn thinking_menu(&self, theme: &Theme, cx: &mut Context<Self>) -> gpui::Div {
        let budget = self.saved("thinking_budget", cx);
        let levels = [
            (Thinking::Off, "Off", "Answer straight away".to_string()),
            (
                Thinking::Budget,
                "Budget",
                budget.map_or("No budget saved for this model".into(), |n| {
                    format!("Up to {n} tokens")
                }),
            ),
            (Thinking::Full, "Full", "As long as the model needs".into()),
        ];
        let rows: Vec<_> = levels
            .into_iter()
            .filter(|(level, ..)| *level != Thinking::Budget || budget.is_some())
            .map(|(level, name, detail)| {
                self.switch_row(
                    format!("think-{name}"),
                    (None, name.into(), detail),
                    self.thinking == level,
                    theme,
                    cx,
                    move |view, cx| {
                        view.thinking = level;
                        view.menu = None;
                        cx.notify();
                    },
                )
            })
            .collect();
        menu_panel(theme)
            .child(menu_title("Thinking", theme, cx))
            .children(rows)
    }

    pub(super) fn skills_menu(&self, theme: &Theme, cx: &mut Context<Self>) -> gpui::Div {
        let panel = menu_panel(theme).child(menu_title("Skills", theme, cx));
        if self.skills.is_empty() {
            return panel.child(menu_hint(
                "No skills. Put a folder with a SKILL.md in ~/.lmkit/skills.",
                theme,
            ));
        }
        let rows: Vec<_> = self
            .skills
            .iter()
            .map(|skill| {
                let name = skill.name.clone();
                self.switch_row(
                    format!("skill-{name}"),
                    (
                        None,
                        format!("{name} ({})", skill.from),
                        skill.description.clone(),
                    ),
                    self.enabled.skills.contains(&name),
                    theme,
                    cx,
                    move |view, cx| {
                        Enabled::flip(&mut view.enabled.skills, &name);
                        view.keep(cx);
                    },
                )
            })
            .collect();
        panel.children(rows)
    }

    /// The Search, Tools and Skills buttons of the composer.
    pub(super) fn tool_count(&self) -> usize {
        usize::from(self.enabled.shell) + usize::from(self.enabled.agents) + self.servers_on()
    }

    pub(super) fn search_button(&self, theme: &Theme, cx: &mut Context<Self>) -> impl IntoElement {
        widgets::chip(
            "chat-search",
            "globe",
            "Web search",
            String::new(),
            if self.enabled.search {
                Kind::Tinted
            } else {
                Kind::Plain
            },
            false,
            theme,
            cx.listener(|view, _: &gpui::ClickEvent, _w, cx| {
                view.enabled.search = !view.enabled.search;
                view.keep(cx);
            }),
        )
    }

    /// Files and shell, switched straight from the chat bar.
    pub(super) fn tools_button(&self, theme: &Theme, cx: &mut Context<Self>) -> impl IntoElement {
        let on = self.enabled.shell;
        div()
            .children(widgets::mark(on, "on:chip-tools".into()))
            .child(widgets::chip(
                "chip-tools",
                "code",
                "Files and shell",
                String::new(),
                if on { Kind::Tinted } else { Kind::Plain },
                self.model_lacks_tools(cx),
                theme,
                cx.listener(|view, _: &gpui::ClickEvent, _w, cx| {
                    view.enabled.shell = !view.enabled.shell;
                    view.keep(cx);
                }),
            ))
    }

    /// What goes with the next message, on the chat bar rather than hidden in
    /// a menu.
    pub(super) fn active_chips(
        &self,
        theme: &Theme,
        cx: &mut Context<Self>,
    ) -> Vec<gpui::AnyElement> {
        let preset = self
            .selected_preset
            .and_then(|i| self.presets.get(i))
            .map(|p| p.name.clone());
        // MCP and Skills are always there to be switched; a preset shows once
        // chosen, by its name.
        let preset = preset.map(|name| {
            widgets::button(
                "chip-preset",
                Some("persona"),
                name,
                Kind::Tinted,
                false,
                theme,
                cx.listener(|view, _: &gpui::ClickEvent, _w, cx| {
                    view.toggle_menu(Menu::Presets, cx)
                }),
            )
            .into_any_element()
        });
        let (servers, skills) = (self.servers_on(), self.enabled.skills.len());
        let switches = [
            ("chip-mcp", "plug", "MCP servers", servers, Menu::Mcp),
            ("chip-skills", "book", "Skills", skills, Menu::Skills),
        ]
        .map(|(id, icon, tip, on, menu)| {
            widgets::chip(
                id,
                icon,
                tip,
                digits(on),
                lit(on),
                false,
                theme,
                cx.listener(move |view, _: &gpui::ClickEvent, _w, cx| view.toggle_menu(menu, cx)),
            )
            .into_any_element()
        });
        preset.into_iter().chain(switches).collect()
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn a_shell_command_names_its_machine() {
        use super::super::terminal::TOOL;
        assert_eq!(on_machine(TOOL, Some("box")), format!("{TOOL} on box"));
        assert_eq!(on_machine(TOOL, None), TOOL);
        assert_eq!(on_machine("read_file", Some("box")), "read_file");
        assert_eq!((word("done"), word("failed")), (None, Some("failed")));
        assert_eq!((digits(0), digits(2)), (String::new(), "2".into()));
    }

    #[test]
    fn always_allow_is_as_narrow_as_the_harm_it_could_do() {
        let on = |machine: Option<&str>, name: &str, arguments: &str| {
            let call = ToolCall {
                id: "c".into(),
                name: name.into(),
                arguments: arguments.into(),
            };
            grant(&call, machine)
        };
        let of = |name: &str, arguments: &str| on(None, name, arguments);
        let said = |name: &str, what: &str| Some((name.to_string(), what.to_string()));
        let terminal = super::super::terminal::TOOL;
        assert_eq!(of(terminal, "{}"), None);
        assert_eq!(
            on(Some("me@box"), terminal, "{}"),
            said(terminal, "me@box\n{}")
        );
        assert_eq!(covers(terminal), "this exact command on this machine");
        assert_eq!(
            of("run_command", r#"{"command":"ls"}"#),
            said("run_command", r#"{"command":"ls"}"#)
        );
        assert_eq!(
            of("write_file", r#"{"path":"a","content":"x"}"#),
            said("write_file", "a")
        );
        assert_eq!(of("write_file", "{}"), None);
        assert_eq!(of("write_file", "nonsense"), None);
        assert_eq!(of("read_file", r#"{"path":"a"}"#), said("read_file", ""));
        assert_eq!(covers("run_command"), "this exact command");
        assert_eq!(covers("write_file"), "writing this file");
        assert_eq!(covers("server__tool"), "this tool");
    }

    #[test]
    fn a_switch_is_lit_only_with_something_on() {
        assert!(lit(0) == Kind::Plain && lit(2) == Kind::Tinted);
    }

    #[test]
    fn long_arguments_are_cut_and_what_would_run_is_shown_whole() {
        assert_eq!(brief("abcdef", 3), "abc…");
        assert_eq!(brief("ab", 3), "ab");
        assert_eq!(asked("web_search", r#"{"query":"rust"}"#), "rust");
        assert_eq!(asked("run_command", r#"{"command":"ls -a"}"#), "ls -a");
        assert_eq!(
            asked("web_fetch", r#"{"url":"https://a.example"}"#),
            "https://a.example"
        );
        for (name, raw) in [
            ("web_search", "not json"),
            ("write_file", r#"{"path":"x"}"#),
        ] {
            assert_eq!(asked(name, raw), raw);
        }
    }
}
