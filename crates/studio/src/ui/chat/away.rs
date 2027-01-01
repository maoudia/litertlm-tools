//! Chats that go on while another is on screen. One that is left at work is
//! set aside whole; what comes for it runs through the same code as for the
//! chat on screen, which steps back meanwhile ([`ChatView::within`]).

use std::collections::{HashMap, HashSet};
use std::path::PathBuf;
use std::sync::Arc;
use std::sync::atomic::{AtomicBool, Ordering};
use std::time::{Duration, Instant};

use gpui::Context;

use super::{ChatView, state_dir_of};
use crate::chat_state::{ChatMsg, ChatState};
use crate::lanes::Claim;
use crate::skills::Skill;

/// What a chat needs to go on by itself.
#[derive(Default)]
pub(super) struct Own {
    /// Tells this chat from the others.
    pub key: u64,
    /// The model of its last request; out of sight, it keeps to it.
    pub model: Option<String>,
    /// Gives up the wait for that model.
    pub stop: Arc<AtomicBool>,
    /// Its turn on that model, for as long as a reply is written.
    pub claim: Option<Claim>,
    /// The question being sent, until the turn has started.
    pub asked: Option<ChatMsg>,
    /// Whether the composer still has that question.
    pub in_box: bool,
}

/// A chat set aside.
#[derive(Default)]
pub(super) struct Away {
    pub state: ChatState,
    pub session: Option<String>,
    pub sending: bool,
    stopping: bool,
    rounds: usize,
    work: HashMap<usize, (Instant, Option<Duration>)>,
    folded: HashSet<usize>,
    pub helpers: HashMap<String, crate::agent::Watched>,
    pub project: Option<PathBuf>,
    skills: Vec<Skill>,
    notice: Option<String>,
    pub own: Own,
}

impl Away {
    fn running(&self) -> bool {
        let mut calls = self.state.msgs.last().into_iter().flat_map(|m| &m.calls);
        calls.any(|c| c.running)
    }

    pub fn at_work(&self) -> bool {
        self.state.busy || self.sending || self.running()
    }

    /// Whether it has more to do, by itself or after a yes.
    pub fn going(&self) -> bool {
        self.at_work() || self.state.unanswered()
    }

    /// Where it stands, for the list of chats.
    pub fn stands(&self) -> &'static str {
        let mut calls = self.state.msgs.last().into_iter().flat_map(|m| &m.calls);
        let asks = calls.any(|c| c.result.is_none() && !c.running);
        let writing = self.state.busy || self.sending;
        if (asks && !writing) || self.helpers.values().any(|w| w.0.pending().is_some()) {
            NEEDS_YOU
        } else if self.sending {
            "Waiting"
        } else if self.at_work() {
            "Working"
        } else if self.state.error.is_some() || self.notice.is_some() {
            "Stopped"
        } else {
            "Done"
        }
    }
}

pub(super) const NEEDS_YOU: &str = "Needs your OK";

impl ChatView {
    fn swap(&mut self, other: &mut Away) {
        use std::mem::swap;
        swap(&mut self.state, &mut other.state);
        swap(&mut self.current_session, &mut other.session);
        swap(&mut self.sending, &mut other.sending);
        swap(&mut self.stopping, &mut other.stopping);
        swap(&mut self.rounds, &mut other.rounds);
        swap(&mut self.work, &mut other.work);
        swap(&mut self.folded, &mut other.folded);
        swap(&mut self.helpers, &mut other.helpers);
        swap(&mut self.projects.current, &mut other.project);
        swap(&mut self.skills, &mut other.skills);
        swap(&mut self.notice, &mut other.notice);
        swap(&mut self.own, &mut other.own);
    }

    /// Do `act` as chat `key`, on screen or not. Nothing when it is gone.
    pub(super) fn within(
        &mut self,
        key: u64,
        cx: &mut Context<Self>,
        act: impl FnOnce(&mut Self, &mut Context<Self>),
    ) {
        if key == self.own.key {
            return act(self, cx);
        }
        let Some(at) = self.away.iter().position(|c| c.own.key == key) else {
            return;
        };
        let mut chat = self.away.remove(at);
        self.swap(&mut chat);
        self.behind = true;
        act(self, cx);
        self.behind = false;
        self.swap(&mut chat);
        self.away.insert(at, chat);
        cx.notify();
    }

    /// Put a blank chat on screen. The one there is set aside while it has
    /// more to do, else let go.
    pub(super) fn leave(&mut self, cx: &mut Context<Self>) {
        let going = self.at_work() || self.state.unanswered();
        if going {
            self.keep_question(cx);
        }
        // One that cannot be saved is in no list: nobody would find it again.
        let kept = going && self.current_session.is_some();
        if !kept {
            self.halt(&self.state, &self.own);
        }
        self.keys += 1;
        let mut chat = Away {
            project: self.projects.current.clone(),
            skills: self.skills.clone(),
            own: Own {
                key: self.keys,
                ..Default::default()
            },
            ..Default::default()
        };
        self.swap(&mut chat);
        if kept {
            self.away.push(chat);
        }
    }

    /// Save the chat with the question on its way, and free the composer.
    fn keep_question(&mut self, cx: &mut Context<Self>) {
        let said = self.state.msgs.len();
        self.state.msgs.extend(self.own.asked.clone());
        self.autosave(cx);
        self.state.msgs.truncate(said);
        if std::mem::take(&mut self.own.in_box) {
            self.empty_composer(cx);
        }
    }

    pub(super) fn empty_composer(&mut self, cx: &mut Context<Self>) {
        self.pending.clear();
        self.input.update(cx, |input, cx| input.set_content("", cx));
    }

    /// Bring chat `id` back if it was set aside. The chat on screen is blank.
    pub(super) fn come_back(&mut self, id: &str, cx: &mut Context<Self>) -> bool {
        let found = self
            .away
            .iter()
            .position(|c| c.session.as_deref() == Some(id));
        let Some(at) = found else {
            return false;
        };
        let mut chat = self.away.remove(at);
        self.swap(&mut chat);
        // A question still on its way shows where it was typed.
        let empty = self.pending.is_empty() && self.input.read(cx).content().is_empty();
        if let Some(asked) = self.own.asked.clone().filter(|_| empty) {
            self.own.in_box = true;
            self.pending = asked.attachments;
            self.input
                .update(cx, |input, cx| input.set_content(&asked.content, cx));
        }
        self.scroll.scroll_to_bottom();
        true
    }

    /// Stop the reply of a chat, or its wait for one.
    fn halt(&self, state: &ChatState, own: &Own) {
        own.stop.store(true, Ordering::SeqCst);
        if let Some(turn) = state.turn {
            self.bridge.cancel_turn(turn);
        }
    }

    /// Stop chat `id` and let go of it: it was deleted.
    pub(super) fn drop_chat(&mut self, id: &str, cx: &mut Context<Self>) {
        let (gone, kept) = std::mem::take(&mut self.away)
            .into_iter()
            .partition(|c: &Away| c.session.as_deref() == Some(id));
        self.away = kept;
        // Its agents stop with it.
        for chat in gone {
            self.halt(&chat.state, &chat.own);
        }
        if self.current_session.as_deref() == Some(id) {
            self.halt(&self.state, &self.own);
            self.state = ChatState::new();
            self.sending = false;
            self.new_chat(cx);
        }
    }

    /// Where chat `id` stands, while it is set aside.
    pub(super) fn stands(&self, id: &str) -> Option<&'static str> {
        let chat = self.away.iter().find(|c| c.session.as_deref() == Some(id));
        chat.map(Away::stands)
    }

    /// Remember the project on screen, if it is not `before`.
    pub(super) fn follow_project(&mut self, before: Option<PathBuf>, cx: &mut Context<Self>) {
        if before != self.projects.current {
            let _ = state_dir_of(&self.cmds).map(|dir| self.projects.save(&dir));
            self.look_around(cx);
        }
    }
}
