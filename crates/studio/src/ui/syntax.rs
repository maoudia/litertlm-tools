//! Colours for the code in a chat's blocks.

use std::cell::RefCell;
use std::collections::HashMap;
use std::ops::Range;
use std::rc::Rc;
use std::sync::LazyLock;

use gpui::{HighlightStyle, rgb};
use syntect::easy::HighlightLines;
use syntect::parsing::SyntaxSet;
use syntect::util::LinesWithEndings;
use two_face::theme::EmbeddedThemeName;

pub type Spans = Rc<Vec<(Range<usize>, HighlightStyle)>>;

static SYNTAXES: LazyLock<SyntaxSet> = LazyLock::new(two_face::syntax::extra_newlines);
static THEMES: LazyLock<two_face::theme::EmbeddedLazyThemeSet> =
    LazyLock::new(two_face::theme::extra);

// shortcut: a longer block stays plain; highlight off the UI thread if that grates.
const LONGEST: usize = 50_000;
const KEPT: usize = 256;

thread_local! {
    static SEEN: RefCell<HashMap<(String, bool, String), Spans>> = RefCell::default();
}

/// The coloured stretches of `code`; none for a language it does not know.
pub fn spans(language: &str, code: &str, dark: bool) -> Spans {
    let key = (language.to_string(), dark, code.to_string());
    // Blocks are drawn again on every frame, and parsing is not free.
    if let Some(spans) = SEEN.with_borrow(|seen| seen.get(&key).cloned()) {
        return spans;
    }
    let spans = Rc::new(parse(language, code, dark));
    SEEN.with_borrow_mut(|seen| {
        if seen.len() >= KEPT {
            seen.clear();
        }
        seen.insert(key, spans.clone());
    });
    spans
}

fn parse(language: &str, code: &str, dark: bool) -> Vec<(Range<usize>, HighlightStyle)> {
    let token = match language {
        "shell" | "console" | "shellscript" => "sh",
        other => other,
    };
    let Some(syntax) = SYNTAXES
        .find_syntax_by_token(token)
        .filter(|_| code.len() <= LONGEST)
    else {
        return Vec::new();
    };
    let theme = THEMES.get(if dark {
        EmbeddedThemeName::OneHalfDark
    } else {
        EmbeddedThemeName::Github
    });
    let plain = theme.settings.foreground;
    let mut lines = HighlightLines::new(syntax, theme);
    let mut spans = Vec::new();
    let mut at = 0;
    for line in LinesWithEndings::from(code) {
        // A line the grammar trips on stays plain.
        for (style, text) in lines.highlight_line(line, &SYNTAXES).unwrap_or_default() {
            let range = at..at + text.len();
            at = range.end;
            let c = style.foreground;
            if Some(c) != plain {
                let colour = u32::from_be_bytes([0, c.r, c.g, c.b]);
                spans.push((
                    range,
                    HighlightStyle {
                        color: Some(rgb(colour).into()),
                        ..Default::default()
                    },
                ));
            }
        }
    }
    spans
}

#[cfg(test)]
mod tests {
    use super::*;

    fn coloured<'a>(code: &'a str, spans: &Spans) -> Vec<&'a str> {
        spans.iter().map(|(r, _)| &code[r.clone()]).collect()
    }

    #[test]
    fn keywords_are_coloured_in_both_themes() {
        let code = "def f():\n    return 'é'\n";
        for dark in [false, true] {
            let found = spans("python", code, dark);
            assert!(coloured(code, &found).contains(&"return"), "{found:?}");
            assert!(found.iter().all(|(_, style)| style.color.is_some()));
        }
        // Asked again, it is remembered, also after another.
        let first = spans("python", code, true);
        spans("python", "x = 1", true);
        assert!(Rc::ptr_eq(&first, &spans("python", code, true)));
    }

    #[test]
    fn the_names_chats_use_are_known() {
        for language in [
            "rust",
            "ts",
            "tsx",
            "toml",
            "bash",
            "shell",
            "json",
            "yaml",
            "dockerfile",
            "kotlin",
            "swift",
        ] {
            let code = "# a \"b\" 1\n// c\nlet x = \"y\"\n";
            assert!(!spans(language, code, false).is_empty(), "{language}");
        }
    }

    #[test]
    fn unknown_and_huge_blocks_stay_plain() {
        assert!(spans("", "return 1", false).is_empty());
        assert!(spans("nope", "return 1", false).is_empty());
        assert!(spans("python", &"return 1\n".repeat(6_000), false).is_empty());
    }

    #[test]
    fn what_is_remembered_is_bounded() {
        for i in 0..KEPT + 2 {
            spans("python", &format!("x = {i}"), false);
        }
        assert!(SEEN.with_borrow(|seen| seen.len()) < KEPT);
    }
}
