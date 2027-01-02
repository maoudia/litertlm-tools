//! Agents at work: the Agents tab, which keeps a model on each accelerator and
//! gives them tasks side by side, and what one agent is doing (its accelerator
//! and speed, its steps, what it asks to run, and the way to stop it).

use std::time::{Duration, Instant};

use gpui::{Context, Entity, FontWeight, Hsla, Task, div, prelude::*};

use super::panel::PanelTab;
use super::tooling::asked;
use super::{ChatView, Menu, copy_button, menu_panel, menu_title, reply, short};
use crate::agent::{self, Job, Watch, Watched};
use crate::engine::{Backend, split_spec};
use crate::lanes::{self, Lane, Seat};
use crate::ui::ActiveModel;
use crate::ui::text_input::{TextInput, TextInputEvent};
use crate::ui::theme::{INNER, PANEL, Theme};
use crate::ui::widgets::{self, Kind};

/// Started with one press. Not the CPU: it makes much heat for little work.
const TOGETHER: [Backend; 2] = [Backend::Npu, Backend::Gpu];

/// Between two looks at the lanes.
const LOOK: Duration = Duration::from_secs(2);
/// Between two redraws while something is under way.
const BEAT: Duration = Duration::from_millis(300);
/// Where the block ids of answers begin; no chat has that many messages.
const ANSWERS: usize = 1_000_000;

/// The block id of the answer of run `id`.
fn answer_id(id: usize) -> usize {
    ANSWERS + id
}

#[derive(Clone, Copy, Default, PartialEq)]
enum Phase {
    #[default]
    Settled,
    Starting(Instant),
    Stopping,
}

/// What is known of a lane, so drawing it reads no file.
#[derive(Default)]
struct Post {
    seat: Option<Seat>,
    /// The model picked for it, at first the one it held last.
    model: Option<String>,
    phase: Phase,
    error: Option<String>,
}

impl Post {
    fn off(&self) -> bool {
        self.phase == Phase::Settled && self.seat.is_none()
    }
}

/// A task given in the Agents tab.
struct Run {
    id: usize,
    job: Job,
    task: String,
    /// Whether its steps are put away.
    folded: bool,
    watch: Watched,
    /// How long it took and what came of it, once it has ended.
    done: Option<(Duration, Result<String, String>)>,
}

pub(super) struct Agents {
    /// In the order of [`Backend::AUTO`].
    posts: [Post; 3],
    /// Looks at the lanes; dropping it stops it.
    looking: Option<Task<()>>,
    /// Whether a redraw is under way every [`BEAT`].
    following: bool,
    tasks: Entity<TextInput>,
    /// Who the next tasks go to.
    job: Job,
    /// Newest first.
    runs: Vec<Run>,
    /// Tasks given so far, for the next one's id.
    given: usize,
    /// Starts a lane; swapped in tests, where no real server answers.
    pub(super) start: fn(&Lane, &str) -> Result<Seat, String>,
}

impl Agents {
    pub(super) fn new(cx: &mut Context<ChatView>) -> Self {
        let tasks = cx.new(|cx| {
            TextInput::new_multiline("One task per line, each goes to its own agent", cx)
        });
        cx.observe(&tasks, |_, _, cx| cx.notify()).detach();
        cx.subscribe(&tasks, |view, _, event, cx| {
            if matches!(event, TextInputEvent::Submit) {
                view.give_work(cx);
            }
        })
        .detach();
        cx.observe_global::<ActiveModel>(|view, cx| view.give_way(cx))
            .detach();
        Self {
            posts: Default::default(),
            looking: None,
            following: false,
            tasks,
            job: Job::default(),
            runs: Vec::new(),
            given: 0,
            start: Lane::start,
        }
    }

    fn post(&mut self, backend: Backend) -> &mut Post {
        &mut self.posts[backend as usize]
    }

    /// The tasks still under way.
    pub(super) fn working(&self) -> impl Iterator<Item = &Watched> {
        self.runs
            .iter()
            .filter(|run| run.done.is_none())
            .map(|run| &run.watch)
    }

    fn starting(&self) -> bool {
        let starting = |post: &Post| matches!(post.phase, Phase::Starting(_));
        self.posts.iter().any(starting)
    }
}

/// Run `work` on a thread of its own: an agent may wait for minutes, and the
/// app has only a few threads for everything else.
pub(super) fn apart<T: Send + 'static>(
    work: impl FnOnce() -> T + Send + 'static,
    cx: &gpui::App,
) -> Task<T> {
    let (tx, rx) = async_channel::bounded(1);
    std::thread::spawn(move || tx.send_blocking(work()));
    cx.background_spawn(async move { rx.recv().await.expect("the thread sends one result") })
}

/// `4 s`, or `2 min 5 s`.
pub(super) fn took(time: Duration) -> String {
    match time.as_secs() {
        s if s < 60 => format!("{s} s"),
        s => format!("{} min {} s", s / 60, s % 60),
    }
}

/// `1 step`, or `4 steps`.
pub(super) fn counted(steps: usize) -> String {
    format!("{steps} step{}", if steps == 1 { "" } else { "s" })
}

/// `NPU · 53 tok/s`, or that it waits for a free model.
fn place(watch: &Watch) -> String {
    match watch.at() {
        // It ends at its next step, which can take a while.
        _ if watch.stopped() => "stopping…".into(),
        None => "waiting for a free model".into(),
        Some((backend, None)) => backend.label().into(),
        Some((backend, Some(speed))) => format!("{} · {speed:.0} tok/s", backend.label()),
    }
}

impl ChatView {
    /// Look at the lanes for as long as someone sees them or one is not off.
    pub(super) fn watch_lanes(&mut self, cx: &mut Context<Self>) {
        if self.agents.looking.is_some() {
            return;
        }
        self.agents.looking = Some(cx.spawn(async move |this, cx| {
            while let Ok(Some(main)) = this.update(cx, |view, cx| view.server(cx)) {
                let look = async move { lanes::all(&main).map(|lane| lane.look()) };
                let found = cx.background_spawn(look).await;
                let needed = this.update(cx, |view, cx| view.saw(found, cx));
                if !needed.unwrap_or(false) {
                    break;
                }
                cx.background_executor().timer(LOOK).await;
            }
            let _ = this.update(cx, |view, _| view.agents.looking = None);
        }));
    }

    /// Note how the lanes were found; whether to look again.
    pub(super) fn saw(
        &mut self,
        found: [(Option<Seat>, Option<String>); 3],
        cx: &mut Context<Self>,
    ) -> bool {
        for (backend, (seat, model)) in Backend::AUTO.into_iter().zip(found) {
            let post = self.agents.post(backend);
            // One on its way up or down says so itself.
            if post.phase != Phase::Settled {
                continue;
            }
            if post.model.is_none() && model.is_some() {
                post.model = model;
                cx.notify();
            }
            self.set_seat(backend, seat, cx);
        }
        self.give_way(cx);
        self.panel.tab == Some(PanelTab::Agents) || self.agents.posts.iter().any(|p| !p.off())
    }

    fn set_seat(&mut self, backend: Backend, seat: Option<Seat>, cx: &mut Context<Self>) {
        let post = self.agents.post(backend);
        if post.seat != seat {
            self.pool.moved(post.seat.take(), seat.as_ref());
            post.seat = seat;
            cx.notify();
        }
    }

    /// One model an accelerator: the lane where the chat's model now is stops.
    fn give_way(&mut self, cx: &mut Context<Self>) {
        if let Some((backend, _)) = self.chat_on(cx) {
            self.stop_lane(backend, cx);
        }
    }

    /// Let go of the agents of a chat that was left or a reply taken back,
    /// which stops them.
    pub(super) fn forget_agents(&mut self) {
        // One that has ended keeps its steps on screen.
        let calls = self.state.msgs.iter().flat_map(|m| &m.calls);
        let seen: Vec<String> = calls
            .filter(|c| c.running || c.result.is_some())
            .map(|c| c.call.id.clone())
            .collect();
        self.helpers.retain(|id, _| seen.contains(id));
    }

    /// Redraw while an agent works or a lane starts.
    pub(super) fn follow(&mut self, cx: &mut Context<Self>) {
        if std::mem::replace(&mut self.agents.following, true) {
            return;
        }
        cx.spawn(async move |this, cx| {
            let mut on = true;
            while on {
                cx.background_executor().timer(BEAT).await;
                let going = this.update(cx, |view, cx| {
                    cx.notify();
                    view.forget_agents();
                    view.agents.following = view.at_work()
                        || view.away.iter().any(|chat| chat.at_work())
                        || view.agents.starting()
                        || view.agents.working().next().is_some();
                    view.agents.following
                });
                on = going.unwrap_or(false);
            }
        })
        .detach();
    }

    /// The installed models `backend` can run.
    fn fitting(&self, backend: Backend, cx: &gpui::App) -> Vec<String> {
        let library = self.library.as_ref().map(|l| l.read(cx));
        library.map_or_else(Vec::new, |l| {
            lanes::fitting(&l.rows, backend, |id| l.info.get(id)?.context)
        })
    }

    /// The model a lane would start with: the one picked while it is still
    /// installed, else the first that fits.
    fn lane_model(&self, backend: Backend, cx: &gpui::App) -> Option<String> {
        let fit = self.fitting(backend, cx);
        let picked = self.agents.posts[backend as usize].model.as_ref();
        picked
            .filter(|id| fit.contains(id))
            .or(fit.first())
            .cloned()
    }

    /// Whether the lane can be started now.
    fn can_start(&self, backend: Backend, cx: &gpui::App) -> bool {
        self.agents.posts[backend as usize].off()
            && self.chat_on(cx).is_none_or(|(taken, _)| taken != backend)
            && self.lane_model(backend, cx).is_some()
    }

    pub(super) fn start_lane(&mut self, backend: Backend, cx: &mut Context<Self>) {
        let model = self.lane_model(backend, cx);
        let (Some(id), true) = (model, self.can_start(backend, cx)) else {
            return;
        };
        self.agents.post(backend).model = Some(id.clone());
        let start = self.agents.start;
        self.turn(backend, Phase::Starting(Instant::now()), cx, move |lane| {
            start(&lane, &id).map(Some)
        });
        self.follow(cx);
    }

    fn stop_lane(&mut self, backend: Backend, cx: &mut Context<Self>) {
        let post = self.agents.post(backend);
        if post.phase != Phase::Settled || post.seat.is_none() {
            return;
        }
        self.set_seat(backend, None, cx);
        self.turn(backend, Phase::Stopping, cx, |lane| {
            lane.stop().map(|_| None)
        });
    }

    /// Bring a lane up or down with `work`, which is slow.
    fn turn(
        &mut self,
        backend: Backend,
        phase: Phase,
        cx: &mut Context<Self>,
        work: impl FnOnce(Lane) -> Result<Option<Seat>, String> + Send + 'static,
    ) {
        let Some(main) = self.server(cx) else { return };
        let post = self.agents.post(backend);
        post.phase = phase;
        post.error = None;
        let work = cx.background_spawn(async move { work(Lane::new(&main, backend)) });
        cx.spawn(async move |this, cx| {
            let done = work.await;
            let _ = this.update(cx, |view, cx| {
                let post = view.agents.post(backend);
                post.phase = Phase::Settled;
                post.error = done.as_ref().err().cloned();
                view.set_seat(backend, done.unwrap_or_default(), cx);
                // The chat may have moved there while it started.
                view.give_way(cx);
                cx.notify();
            });
        })
        .detach();
        self.watch_lanes(cx);
        cx.notify();
    }

    /// Whether an agent would find a model now.
    fn can_work(&self, cx: &gpui::App) -> bool {
        self.chat_on(cx).is_some() || self.agents.posts.iter().any(|post| post.seat.is_some())
    }

    /// Start an agent for each line written, all at the same time.
    fn give_work(&mut self, cx: &mut Context<Self>) {
        if !self.can_work(cx) {
            return;
        }
        let text = self.agents.tasks.read(cx).content().to_string();
        let config = self.agent_config(Watch::default(), cx);
        let context = self.tool_context();
        let tasks = text.lines().map(str::trim).filter(|task| !task.is_empty());
        for (at, task) in tasks.enumerate() {
            let id = self.agents.given;
            self.agents.given += 1;
            let began = Instant::now();
            let job = self.agents.job;
            let run = Run {
                id,
                job,
                folded: false,
                task: task.into(),
                watch: Watched::default(),
                done: None,
            };
            let config = agent::Config {
                watch: run.watch.0.clone(),
                ..config.clone()
            };
            let (context, task) = (context.clone(), run.task.clone());
            // The newest batch is on top, its tasks in the order written.
            self.agents.runs.insert(at, run);
            let work = apart(move || agent::run(&config, &context, job, &task), cx);
            cx.spawn(async move |this, cx| {
                let result = work.await;
                let done = Some((began.elapsed(), result));
                let _ = this.update(cx, |view, cx| {
                    for run in view.agents.runs.iter_mut().filter(|run| run.id == id) {
                        run.done = done.clone();
                        run.folded = true;
                    }
                    cx.notify();
                });
            })
            .detach();
        }
        self.agents
            .tasks
            .update(cx, |tasks, cx| tasks.set_content("", cx));
        self.follow(cx);
        cx.notify();
    }

    /// The speed last reached by the agent now working on `backend`.
    pub(super) fn speed_on(&self, backend: Backend) -> Option<f64> {
        let calls = self.state.msgs.last().into_iter().flat_map(|m| &m.calls);
        calls
            .filter(|c| c.running)
            .filter_map(|c| self.helpers.get(&c.call.id))
            .chain(self.agents.working())
            .filter_map(|w| w.0.at())
            .find(|(at, _)| *at == backend)?
            .1
    }

    /// In the top row: which accelerators have a model, and the way to the
    /// Agents tab.
    pub(super) fn lanes_chip(&self, theme: &Theme, cx: &mut Context<Self>) -> impl IntoElement {
        let chat = self.chat_on(cx).map(|(backend, _)| backend);
        // A question is only seen in the tab: say there is one.
        let asking = self.agents.working().any(|w| w.0.pending().is_some());
        let (label, kind) = if asking {
            ("An agent asks", Kind::Tinted)
        } else {
            ("Agents", Kind::Plain)
        };
        widgets::chip(
            "chat-lanes",
            "fork",
            "Models at work on each accelerator",
            label.into(),
            kind,
            false,
            theme,
            cx.listener(|view, _: &gpui::ClickEvent, _w, cx| {
                view.toggle_panel(PanelTab::Agents, cx)
            }),
        )
        .children(Backend::AUTO.map(|backend| {
            let lit = chat == Some(backend) || self.agents.posts[backend as usize].seat.is_some();
            let (ink, fill, edge) = if lit {
                (theme.on_accent, theme.accent, theme.accent)
            } else {
                (theme.muted, theme.card, theme.border)
            };
            widgets::accelerator(backend, 12., ink)
                .relative()
                .px_1p5()
                .rounded_full()
                .border_1()
                .border_color(edge)
                .bg(fill)
                .text_xs()
                .children(widgets::mark(lit, format!("on:lit-{}", backend.id())))
        }))
    }

    pub(super) fn agents_tab(&self, theme: &Theme, cx: &mut Context<Self>) -> gpui::Div {
        div()
            .flex()
            .flex_col()
            .gap_4()
            .child(self.lanes_part(theme, cx))
            .child(self.work_part(theme, cx))
            .children(
                self.agents
                    .runs
                    .iter()
                    .map(|run| self.run_part(run, theme, cx)),
            )
    }

    /// The three accelerators side by side, and what holds for all of them.
    fn lanes_part(&self, theme: &Theme, cx: &mut Context<Self>) -> gpui::Div {
        let startable = TOGETHER.map(|b| self.can_start(b, cx)).contains(&true);
        let running = self.agents.posts.iter().any(|post| post.seat.is_some());
        let errors = Backend::AUTO.into_iter().zip(&self.agents.posts);
        let errors = errors.filter_map(|(b, post)| {
            let text = format!("{}: {}", b.label(), post.error.as_ref()?);
            Some(widgets::error_banner(&text, theme))
        });
        let picking = match self.menu {
            Some(Menu::Lane(backend)) => Some(backend),
            _ => None,
        };
        div()
            .flex()
            .flex_col()
            .gap_3()
            // A click anywhere else puts the list of models away.
            .when(picking.is_some(), |this| {
                this.on_mouse_down_out(cx.listener(|view, _, _, cx| {
                    view.menu = None;
                    cx.notify();
                }))
            })
            .child(
                div()
                    .flex()
                    .gap_2()
                    .children(Backend::AUTO.map(|backend| self.lane_part(backend, theme, cx))),
            )
            .children(picking.map(|backend| self.lane_menu(backend, theme, cx)))
            .children(errors)
            .child(
                div()
                    .flex()
                    .items_center()
                    .gap_2()
                    .child(
                        div()
                            .flex_1()
                            .min_w_0()
                            .text_xs()
                            .text_color(theme.muted)
                            .child("Each one keeps its model in memory. The CPU runs hot: start it only if needed."),
                    )
                    .children(running.then(|| {
                        widgets::button(
                            "lanes-stop",
                            None,
                            "Stop all",
                            Kind::Plain,
                            false,
                            theme,
                            cx.listener(|view, _: &gpui::ClickEvent, _w, cx| {
                                for backend in Backend::AUTO {
                                    view.stop_lane(backend, cx);
                                }
                            }),
                        )
                    }))
                    .child(widgets::button(
                        "lanes-start",
                        None,
                        "Start NPU and GPU",
                        Kind::Primary,
                        !startable,
                        theme,
                        cx.listener(|view, _: &gpui::ClickEvent, _w, cx| {
                            for backend in TOGETHER {
                                view.start_lane(backend, cx);
                            }
                        }),
                    )),
            )
    }

    /// The state of a lane in a word or two, and its colour.
    fn lane_state(&self, backend: Backend, chat: bool, theme: &Theme) -> (String, Hsla) {
        let post = &self.agents.posts[backend as usize];
        match post.phase {
            Phase::Starting(since) => {
                return (
                    format!("Starting · {}", took(since.elapsed())),
                    theme.accent,
                );
            }
            Phase::Stopping => return ("Stopping".into(), theme.muted),
            Phase::Settled => {}
        }
        if (chat || post.seat.is_some()) && self.pool.busy(backend) {
            let speed = self.speed_on(backend);
            let speed = speed.map_or_else(String::new, |s| format!(" · {s:.0} tok/s"));
            return (format!("Working{speed}"), theme.accent);
        }
        match (chat, post.seat.is_some()) {
            (true, _) => ("Chat".into(), theme.ok),
            (_, true) => ("Ready".into(), theme.ok),
            _ => ("Off".into(), theme.muted),
        }
    }

    fn lane_part(&self, backend: Backend, theme: &Theme, cx: &mut Context<Self>) -> gpui::Div {
        let id = backend.id();
        let chat = self.chat_on(cx).filter(|(taken, _)| *taken == backend);
        let seat = self.agents.posts[backend as usize].seat.as_ref();
        let (state, color) = self.lane_state(backend, chat.is_some(), theme);
        let held = chat.as_ref().map(|(_, spec)| spec);
        let model = held
            .or(seat.map(|seat| &seat.spec))
            .map(|spec| split_spec(spec).0.to_string())
            .or_else(|| self.lane_model(backend, cx));
        let can_start = self.can_start(backend, cx);
        let name = model.map(|id| short(&crate::ui::model_name(&id, cx)).to_string());
        let nothing = format!(
            "No installed model runs on the {}. Get one in Downloads.",
            backend.label()
        );
        let small = |text: String| div().text_xs().text_color(theme.muted).child(text);
        let model = match name {
            None => small(nothing)
                .debug_selector(move || format!("lane-none-{id}"))
                .into_any_element(),
            Some(name) if can_start => div()
                .id(format!("lane-model-{id}"))
                .debug_selector(move || format!("lane-model-{id}"))
                .px_2()
                .py_1()
                .rounded(INNER)
                .border_1()
                .border_color(theme.field_border)
                .bg(theme.field)
                .flex()
                .gap_1()
                .text_sm()
                .cursor_pointer()
                .hover(|s| s.bg(theme.hover))
                .on_click(cx.listener(move |view, _: &gpui::ClickEvent, _w, cx| {
                    view.toggle_menu(Menu::Lane(backend), cx)
                }))
                .child(div().flex_1().min_w_0().truncate().child(name))
                .child(div().text_color(theme.muted).child("▾"))
                .into_any_element(),
            Some(name) => div().text_sm().truncate().child(name).into_any_element(),
        };
        let action = if chat.is_some() {
            small("Agents use it too, when the others are busy.".into())
                .min_w_0()
                .into_any_element()
        } else if seat.is_some() {
            widgets::button(
                format!("lane-stop-{id}"),
                None,
                "Stop",
                Kind::Plain,
                false,
                theme,
                cx.listener(move |view, _: &gpui::ClickEvent, _w, cx| view.stop_lane(backend, cx)),
            )
            .into_any_element()
        } else {
            widgets::button(
                format!("lane-start-{id}"),
                None,
                "Start",
                Kind::Plain,
                !can_start,
                theme,
                cx.listener(move |view, _: &gpui::ClickEvent, _w, cx| view.start_lane(backend, cx)),
            )
            .into_any_element()
        };
        let word = state.split(' ').next().unwrap_or_default().to_string();
        widgets::card(theme)
            .flex_1()
            .min_w_0()
            .p_3()
            .gap_2()
            .child(widgets::accelerator(backend, 16., theme.fg).font_weight(FontWeight::BOLD))
            .child(
                div()
                    .debug_selector(move || format!("lane-{id}-{word}"))
                    .text_xs()
                    .text_color(color)
                    .child(state),
            )
            .child(model)
            .child(div().flex_1())
            .child(div().flex().child(action))
    }

    /// The models to pick from for a lane.
    fn lane_menu(&self, backend: Backend, theme: &Theme, cx: &mut Context<Self>) -> gpui::Div {
        let chosen = self.lane_model(backend, cx);
        let title = match backend {
            Backend::Gpu => "Models for the GPU",
            Backend::Npu => "Models for the NPU",
            Backend::Cpu => "Models for the CPU",
        };
        let rows = self.fitting(backend, cx).into_iter().map(|id| {
            let on = chosen.as_ref() == Some(&id);
            let kind = if on { Kind::Tinted } else { Kind::Plain };
            let mark = widgets::mark(on, format!("on:lane-{}-{id}", backend.id()));
            let name = crate::ui::model_name(&id, cx);
            div().flex().children(mark).child(widgets::button(
                format!("lane-{}-{id}", backend.id()),
                None,
                name,
                kind,
                false,
                theme,
                cx.listener(move |view, _: &gpui::ClickEvent, _w, cx| {
                    view.agents.post(backend).model = Some(id.clone());
                    view.menu = None;
                    cx.notify();
                }),
            ))
        });
        let rows: Vec<_> = rows.collect();
        menu_panel(theme)
            .child(menu_title(title, theme, cx))
            .children(rows)
    }

    fn work_part(&self, theme: &Theme, cx: &mut Context<Self>) -> gpui::Div {
        let ready = self.can_work(cx);
        let blank = self.agents.tasks.read(cx).content().trim().is_empty();
        let hint = if ready {
            "Shift+Enter adds a line, Enter runs. More tasks than models wait their turn."
        } else {
            "Start a model above, or load one for the chat, to give work."
        };
        let jobs = widgets::segmented(theme).children(Job::ALL.map(|job| {
            widgets::segment(
                format!("job-{}", job.id()),
                job.icon(),
                job.label(),
                self.agents.job == job,
                theme,
                cx.listener(move |view, _: &gpui::ClickEvent, _w, cx| {
                    view.agents.job = job;
                    cx.notify();
                }),
            )
        }));
        div()
            .flex()
            .flex_col()
            .gap_2()
            .child(div().font_weight(FontWeight::BOLD).child("Give work to"))
            .child(div().flex().child(jobs))
            .child(
                div()
                    .text_xs()
                    .text_color(theme.muted)
                    .child(self.agents.job.about()),
            )
            .child(self.agents.tasks.clone())
            .child(
                div()
                    .flex()
                    .items_center()
                    .gap_2()
                    .child(
                        div()
                            .flex_1()
                            .min_w_0()
                            .text_xs()
                            .text_color(theme.muted)
                            .children(
                                (!ready)
                                    .then(|| div().debug_selector(|| "agents-why-not".to_string())),
                            )
                            .child(hint),
                    )
                    .child(widgets::button(
                        "agents-run",
                        None,
                        "Run",
                        Kind::Primary,
                        !ready || blank,
                        theme,
                        cx.listener(|view, _: &gpui::ClickEvent, _w, cx| view.give_work(cx)),
                    )),
            )
    }

    /// One task given here: at work, or what came of it.
    fn run_part(&self, run: &Run, theme: &Theme, cx: &mut Context<Self>) -> gpui::Div {
        let id = run.id;
        let part = div()
            .debug_selector(move || format!("run-{id}"))
            .flex()
            .flex_col()
            .gap_2()
            .pt_4()
            .border_t_1()
            .border_color(theme.border)
            .child(
                div()
                    .px_3()
                    .py_2()
                    .rounded(PANEL)
                    .bg(theme.person_soft)
                    .text_sm()
                    .child(run.task.clone()),
            );
        let Some((time, result)) = &run.done else {
            return part.child(self.agent_at_work(&run.watch.0, &format!("run-{id}"), theme, cx));
        };
        let at = run.watch.0.at().map(|(backend, speed)| {
            let speed = speed.map_or_else(String::new, |s| format!(" · {s:.0} tok/s"));
            format!("{}{speed} · ", backend.label())
        });
        let about = format!("{}{}", at.unwrap_or_default(), took(*time));
        let text = match result {
            Ok(answer) => answer.clone(),
            Err(error) => format!("Failed: {error}"),
        };
        let added = text.clone();
        let failed = result.is_err();
        let steps = run.watch.0.steps();
        let folded = run.folded;
        let head = format!(
            "{} · {} {}",
            run.job.label(),
            counted(steps.iter().filter(|s| !s.heads).count()),
            if folded { "▸" } else { "▾" }
        );
        let fold = widgets::activity(run.job.icon(), head, false, theme)
            .id(format!("run-steps-{id}"))
            .debug_selector(move || format!("run-steps-{id}"))
            .px_3()
            .cursor_pointer()
            .on_click(cx.listener(move |view, _: &gpui::ClickEvent, _w, cx| {
                for run in view.agents.runs.iter_mut().filter(|run| run.id == id) {
                    run.folded = !run.folded;
                }
                cx.notify();
            }));
        part.child(fold)
            .children((!folded).then(|| steps_part(&run.watch.0, &format!("run-{id}"), theme)))
            .child(
                div()
                    .debug_selector(move || {
                        format!("run-{id}-{}", if failed { "failed" } else { "done" })
                    })
                    .px_3()
                    .text_sm()
                    .when(failed, |this| this.text_color(theme.danger))
                    .child(reply(answer_id(id), &text, theme, None)),
            )
            .child(
                div()
                    .flex()
                    .items_center()
                    .gap_1()
                    .px_3()
                    .child(
                        div()
                            .flex_1()
                            .text_xs()
                            .text_color(theme.muted)
                            .child(about),
                    )
                    .child(copy_button(format!("run-copy-{id}"), text, theme))
                    .child(widgets::icon_button(
                        format!("run-add-{id}"),
                        "continue",
                        "Add to message",
                        theme,
                        cx.listener(move |view, _: &gpui::ClickEvent, _w, cx| {
                            view.quote_text(&added, cx)
                        }),
                    ))
                    .child(widgets::icon_button(
                        format!("run-remove-{id}"),
                        "trash",
                        "Remove",
                        theme,
                        cx.listener(move |view, _: &gpui::ClickEvent, _w, cx| {
                            view.agents.runs.retain(|run| run.id != id);
                            cx.notify();
                        }),
                    )),
            )
    }

    /// A working agent, live. `key` tells its buttons from those of others.
    pub(super) fn agent_at_work(
        &self,
        watch: &Watch,
        key: &str,
        theme: &Theme,
        cx: &mut Context<Self>,
    ) -> gpui::Div {
        let answer = |yes: bool| {
            let watch = watch.clone();
            cx.listener(move |_, _: &gpui::ClickEvent, _w, cx| {
                watch.answer(yes);
                cx.notify();
            })
        };
        let question = watch.pending().map(|call| {
            div()
                .flex()
                .flex_col()
                .gap_1()
                .child(
                    div()
                        .px_2()
                        .py_1p5()
                        .rounded(INNER)
                        .bg(theme.hover)
                        .font_family("Menlo")
                        .text_xs()
                        .child(asked(&call.name, &call.arguments)),
                )
                .child(
                    div()
                        .flex()
                        .justify_end()
                        .gap_2()
                        .child(widgets::button(
                            format!("helper-deny-{key}"),
                            None,
                            "Deny",
                            Kind::Plain,
                            false,
                            theme,
                            answer(false),
                        ))
                        .child(widgets::button(
                            format!("helper-allow-{key}"),
                            None,
                            "Allow once",
                            Kind::Primary,
                            false,
                            theme,
                            answer(true),
                        )),
                )
        });
        let stopped = watch.clone();
        div()
            .flex()
            .flex_col()
            .gap_1()
            .child(steps_part(watch, key, theme))
            .children(question)
            .child(
                div()
                    .flex()
                    .items_center()
                    .gap_2()
                    .px_3()
                    .child(
                        div()
                            .flex_1()
                            .text_xs()
                            .text_color(theme.accent)
                            .child(place(watch)),
                    )
                    .child(widgets::button(
                        format!("helper-stop-{key}"),
                        None,
                        "Stop",
                        Kind::Plain,
                        false,
                        theme,
                        cx.listener(move |_, _: &gpui::ClickEvent, _w, cx| {
                            stopped.stop();
                            cx.notify();
                        }),
                    )),
            )
    }
}

/// The time shown beside a step: not under a second, and not for an agent,
/// whose own time is that of the steps under it.
fn time_of(step: &agent::Step) -> Option<Duration> {
    match step.heads {
        true => None,
        false => step.took.filter(|took| took.as_secs() > 0),
    }
}

/// What an agent did and is doing, a line each.
pub(super) fn steps_part(watch: &Watch, key: &str, theme: &Theme) -> gpui::Div {
    let steps = watch.steps().into_iter().enumerate().map(|(n, step)| {
        let live = step.took.is_none();
        let time = time_of(&step);
        let heads = step.heads;
        widgets::activity(step.icon, step.text, heads, theme)
            .debug_selector({
                let key = key.to_string();
                move || format!("step-{key}-{n}")
            })
            .map(|this| if heads { this } else { this.pl_6() })
            .children(time.map(|t| div().text_xs().text_color(theme.muted).child(took(t))))
            .children(live.then(|| widgets::spinner(format!("step-live-{key}-{n}"), theme)))
    });
    div().flex().flex_col().gap_1p5().px_3().children(steps)
}

/// States a test cannot reach without a slow start or a real answer.
#[cfg(all(test, unix))]
impl Agents {
    pub(super) fn tasks(&self) -> Entity<TextInput> {
        self.tasks.clone()
    }

    pub(super) fn follows(&self) -> bool {
        self.following
    }

    pub(super) fn chosen(&self, backend: Backend) -> Option<String> {
        self.posts[backend as usize].model.clone()
    }

    pub(super) fn looks(&self) -> bool {
        self.looking.is_some()
    }

    pub(super) fn error(&self, backend: Backend) -> Option<String> {
        self.posts[backend as usize].error.clone()
    }

    pub(super) fn set_phase(&mut self, backend: Backend, starting: bool) {
        self.post(backend).phase = if starting {
            Phase::Starting(Instant::now())
        } else {
            Phase::Settled
        };
    }

    pub(super) fn pretend_run(&mut self, task: &str) -> Watch {
        let run = Run {
            id: 0,
            job: Job::default(),
            folded: false,
            task: task.into(),
            watch: Watched::default(),
            done: None,
        };
        let watch = run.watch.0.clone();
        self.runs.push(run);
        watch
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn an_agent_says_where_it_is_and_how_long_it_took() {
        let watch = Watch::default();
        assert_eq!(place(&watch), "waiting for a free model");
        watch.sits(Backend::Npu, None);
        assert_eq!(place(&watch), "NPU");
        watch.sits(Backend::Npu, Some(53.4));
        assert_eq!(place(&watch), "NPU · 53 tok/s");
        watch.stop();
        assert_eq!(place(&watch), "stopping…");
        assert_eq!([1, 2].map(counted), ["1 step", "2 steps"]);
        assert_eq!(took(Duration::from_secs(59)), "59 s");
        assert_eq!(took(Duration::from_secs(60)), "1 min 0 s");
        assert_eq!(took(Duration::from_secs(125)), "2 min 5 s");
        assert!(answer_id(0) >= ANSWERS && answer_id(2) == answer_id(1) + 1);
    }

    #[test]
    fn a_step_that_took_a_while_says_so() {
        let time = |heads, millis| {
            time_of(&agent::Step {
                icon: "brain",
                text: String::new(),
                heads,
                began: Instant::now(),
                took: Some(Duration::from_millis(millis)),
            })
        };
        assert_eq!(time(false, 999), None);
        assert_eq!(time(false, 2000), Some(Duration::from_secs(2)));
        assert_eq!(time(true, 2000), None);
    }
}
