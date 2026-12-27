//! Colour tokens for the GPUI views: light and dark palettes, following the
//! system unless the user picked one.

use std::path::Path;
use std::sync::atomic::{AtomicU8, Ordering};

use gpui::{App, Hsla, Pixels, WindowAppearance, px, rgb, rgba};

/// The one shape: a control is a capsule (`rounded_full`), a panel takes
/// `PANEL`, and what sits inside a panel takes `INNER`.
pub const PANEL: Pixels = px(20.);
pub const INNER: Pixels = px(12.);

#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub enum Mode {
    System,
    Light,
    Dark,
}

static MODE: AtomicU8 = AtomicU8::new(0);
/// Tests that change the process-wide mode take turns.
#[cfg(test)]
pub(crate) fn mode_lock() -> std::sync::MutexGuard<'static, ()> {
    static LOCK: std::sync::Mutex<()> = std::sync::Mutex::new(());
    LOCK.lock()
        .unwrap_or_else(std::sync::PoisonError::into_inner)
}
const MODE_FILE: &str = "theme";

pub fn mode() -> Mode {
    match MODE.load(Ordering::Relaxed) {
        1 => Mode::Light,
        2 => Mode::Dark,
        _ => Mode::System,
    }
}

fn store(mode: Mode) {
    MODE.store(mode as u8, Ordering::Relaxed);
}

/// Read the saved choice; a missing or unknown value means "follow system".
pub fn load_mode(state_dir: &Path) {
    store(match std::fs::read_to_string(state_dir.join(MODE_FILE)) {
        Ok(s) if s.trim() == "light" => Mode::Light,
        Ok(s) if s.trim() == "dark" => Mode::Dark,
        _ => Mode::System,
    });
}

pub fn set_mode(mode: Mode, state_dir: Option<&Path>, cx: &mut App) {
    store(mode);
    if let Some(dir) = state_dir {
        let name = match mode {
            Mode::System => "system",
            Mode::Light => "light",
            Mode::Dark => "dark",
        };
        let _ = std::fs::write(dir.join(MODE_FILE), name);
    }
    cx.refresh_windows();
}

fn dark(app: &App) -> bool {
    match mode() {
        Mode::Light => false,
        Mode::Dark => true,
        Mode::System => matches!(
            app.window_appearance(),
            WindowAppearance::Dark | WindowAppearance::VibrantDark
        ),
    }
}

/// Pre-resolved palette for one frame. Blue (`accent`) is the model and what
/// it does, orange (`person`) is what the user wrote: never the other way round.
#[derive(Clone, Copy)]
pub struct Theme {
    pub bg: Hsla,
    pub sidebar: Hsla,
    pub fg: Hsla,
    pub muted: Hsla,
    pub accent: Hsla,
    pub on_accent: Hsla,
    pub accent_soft: Hsla,
    pub card: Hsla,
    pub hover: Hsla,
    pub border: Hsla,
    pub danger: Hsla,
    pub danger_bg: Hsla,
    pub ok: Hsla,
    pub ok_bg: Hsla,
    pub warn: Hsla,
    pub warn_bg: Hsla,
    pub field: Hsla,
    pub field_border: Hsla,
    pub person: Hsla,
    pub person_soft: Hsla,
    /// The groove of a segmented control, and its raised cell.
    pub track: Hsla,
    pub selected: Hsla,
}

impl Theme {
    pub fn new(app: &App) -> Self {
        Self::palette(dark(app))
    }

    fn palette(dark: bool) -> Self {
        let c = |light: u32, night: u32| -> Hsla { rgb(if dark { night } else { light }).into() };
        let a = |light: u32, night: u32| -> Hsla { rgba(if dark { night } else { light }).into() };
        // Blue-tinted neutrals. Every text colour reaches 4.5:1 on its grounds.
        Self {
            bg: c(0xf4f5f9, 0x15171e),
            sidebar: c(0xeaecf3, 0x1c1f28),
            fg: c(0x1b1d26, 0xf0f1f6),
            muted: c(0x585d6e, 0xa9aec0),
            accent: c(0x2457c5, 0x8ab0ff),
            on_accent: c(0xffffff, 0x0c1a38),
            accent_soft: a(0x2457c51a, 0x5b8dff30),
            card: c(0xffffff, 0x22252f),
            hover: a(0x1b1d260c, 0xffffff12),
            border: a(0x1b1d2618, 0xffffff1c),
            danger: c(0xb3141f, 0xff8a85),
            danger_bg: a(0xe5383b1a, 0xff5a552b),
            ok: c(0x176b34, 0x5fd68a),
            ok_bg: a(0x2ea84f22, 0x3ccf6e29),
            // Yellow, so a warning is not taken for the person's orange.
            warn: c(0x7a5200, 0xf5cb5c),
            warn_bg: a(0xf2b20030, 0xf2b20029),
            field: c(0xffffff, 0x181a22),
            field_border: a(0x1b1d2630, 0xffffff30),
            person: c(0x9c4007, 0xffa563),
            person_soft: a(0xf0802e33, 0xf0802e47),
            track: a(0x1b1d2612, 0xffffff14),
            selected: c(0xffffff, 0x3a3f4e),
        }
    }
}

pub fn fg(app: &App) -> Hsla {
    Theme::new(app).fg
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn light_and_dark_differ_and_text_contrasts() {
        let (light, dark) = (Theme::palette(false), Theme::palette(true));
        assert_ne!(light.bg, dark.bg);
        assert!(light.bg.l > light.fg.l);
        assert!(dark.bg.l < dark.fg.l);
    }

    #[test]
    fn text_is_readable_on_every_ground() {
        fn luminance(c: gpui::Rgba) -> f32 {
            let [r, g, b] = [c.r, c.g, c.b].map(|v| {
                if v <= 0.04045 {
                    v / 12.92
                } else {
                    ((v + 0.055) / 1.055).powf(2.4)
                }
            });
            0.2126 * r + 0.7152 * g + 0.0722 * b
        }
        for (mode, t) in [
            ("light", Theme::palette(false)),
            ("dark", Theme::palette(true)),
        ] {
            let check = |name: &str, text: Hsla, layers: &[Hsla]| {
                let ground = layers[1..].iter().fold(layers[0], |g, l| g.blend(*l));
                let (a, b) = (luminance(text.into()), luminance(ground.into()));
                let ratio = (a.max(b) + 0.05) / (a.min(b) + 0.05);
                assert!(ratio >= 4.5, "{mode} {name}: {ratio:.2}");
            };
            check("primary button", t.on_accent, &[t.accent]);
            check("open page", t.accent, &[t.sidebar, t.accent_soft]);
            check("chosen segment", t.fg, &[t.selected]);
            check("user bubble", t.fg, &[t.bg, t.person_soft]);
            check("user bubble", t.fg, &[t.card, t.person_soft]);
            check("user file", t.person, &[t.bg, t.person_soft]);
            check("user file", t.person, &[t.card, t.person_soft]);
            let levels = [
                ("danger", t.danger, t.danger_bg),
                ("warn", t.warn, t.warn_bg),
                ("ok", t.ok, t.ok_bg),
                ("accent", t.accent, t.accent_soft),
                ("muted", t.muted, t.hover),
            ];
            for ground in [t.bg, t.sidebar, t.card, t.field] {
                check("text", t.fg, &[ground]);
                check("muted", t.muted, &[ground]);
                check("other segment", t.muted, &[ground, t.track]);
            }
            for (name, text, soft) in levels {
                check(name, text, &[t.selected]);
                for ground in [t.bg, t.card] {
                    check(name, text, &[ground]);
                    check(name, text, &[ground, soft]);
                    check(name, text, &[ground, t.hover]);
                    check(name, text, &[ground, t.track]);
                    // The time of a log line that is in trouble.
                    check("muted on it", t.muted, &[ground, soft]);
                }
            }
        }
    }

    #[test]
    fn unknown_saved_mode_follows_system() {
        let _guard = mode_lock();
        let dir = tempfile::tempdir().unwrap();
        std::fs::write(dir.path().join(MODE_FILE), "purple").unwrap();
        load_mode(dir.path());
        assert_eq!(mode(), Mode::System);
    }

    #[gpui::test]
    fn each_mode_is_applied_saved_and_read_back(cx: &mut gpui::TestAppContext) {
        let _guard = mode_lock();
        let dir = tempfile::tempdir().unwrap();
        for (mode_set, saved, is_dark) in [
            (Mode::Light, "light", false),
            (Mode::Dark, "dark", true),
            // The test window reports a light appearance.
            (Mode::System, "system", false),
        ] {
            cx.update(|cx| {
                set_mode(mode_set, Some(dir.path()), cx);
                assert_eq!(dark(cx), is_dark);
                assert_eq!(fg(cx), Theme::palette(is_dark).fg);
            });
            assert_eq!(
                std::fs::read_to_string(dir.path().join(MODE_FILE)).unwrap(),
                saved
            );
            store(Mode::System);
            load_mode(dir.path());
            assert_eq!(mode(), mode_set);
        }
        cx.update(|cx| set_mode(Mode::Light, None, cx));
        assert_eq!(mode(), Mode::Light);
        store(Mode::System);
    }
}
