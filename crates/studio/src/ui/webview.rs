//! An HTML page inside the window: the system web view on macOS, laid over
//! the space given to it. Elsewhere, and in tests, the space stays empty.
//! Left out of coverage, with [`reveal`]: they need the real platform.

use std::path::Path;

use gpui::{App, IntoElement, Styled, canvas};

/// Whether pages can be shown in the window.
pub const SHOWN: bool = cfg!(any(target_os = "macos", test));

/// Point at a file in the file manager. gpui's test platform cannot, so tests
/// see the path asked for.
pub fn reveal(path: &Path, cx: &mut App) {
    #[cfg(not(test))]
    cx.reveal_path(path);
    #[cfg(test)]
    cx.open_url(&format!("file://{}", path.display()));
}

#[cfg(any(not(target_os = "macos"), test))]
pub fn page(_key: usize, _html: &str, _covered: bool) -> impl IntoElement + use<> {
    canvas(|_, _, _| (), |_, _, _, _| ()).size_full()
}

/// The page `html`, one web view for each `key`. It is cut where its
/// surroundings are, and hidden while `covered` by something gpui draws.
// shortcut: apart from `covered`, the web view draws above everything gpui
// paints; say covered for any new overlay that can reach it.
#[cfg(all(target_os = "macos", not(test)))]
pub fn page(key: usize, html: &str, covered: bool) -> impl IntoElement + use<> {
    use std::rc::Rc;

    let html = crate::preview::document(html);
    canvas(
        |_, _, _| (),
        move |bounds, (), window, _| {
            let visible = bounds.intersect(&window.content_mask().bounds);
            // gpui drops this state when a frame no longer paints it (panel
            // closed, other tab, other page), which removes the web view.
            window.with_global_id(("page", key).into(), |id, window| {
                window.with_element_state(id, |kept: Option<(String, Rc<Option<Page>>)>, window| {
                    let kept = kept
                        .filter(|(shown, page)| *shown == html && page.is_some())
                        .unwrap_or_else(|| (html.clone(), Rc::new(Page::new(&html, window))));
                    if let Some(page) = kept.1.as_ref() {
                        page.place(bounds, visible, covered);
                    }
                    ((), kept)
                })
            });
        },
    )
    .size_full()
}

/// The web view, inside a native view of its own that cuts it off.
#[cfg(all(target_os = "macos", not(test)))]
struct Page {
    view: wry::WebView,
    frame: objc2::rc::Retained<objc2_app_kit::NSView>,
}

#[cfg(all(target_os = "macos", not(test)))]
struct Holder<'a>(&'a objc2_app_kit::NSView);

#[cfg(all(target_os = "macos", not(test)))]
impl raw_window_handle::HasWindowHandle for Holder<'_> {
    fn window_handle(
        &self,
    ) -> Result<raw_window_handle::WindowHandle<'_>, raw_window_handle::HandleError> {
        let handle =
            raw_window_handle::AppKitWindowHandle::new(std::ptr::NonNull::from(self.0).cast());
        // The view outlives the borrow of `self`.
        Ok(unsafe { raw_window_handle::WindowHandle::borrow_raw(handle.into()) })
    }
}

/// The view gpui draws in.
#[cfg(all(target_os = "macos", not(test)))]
fn root(window: &gpui::Window) -> Option<&objc2_app_kit::NSView> {
    use raw_window_handle::{HasWindowHandle, RawWindowHandle};

    match HasWindowHandle::window_handle(window).ok()?.as_raw() {
        // gpui's view lives as long as its window, borrowed here.
        RawWindowHandle::AppKit(handle) => Some(unsafe { handle.ns_view.cast().as_ref() }),
        _ => None,
    }
}

#[cfg(all(target_os = "macos", not(test)))]
impl Page {
    fn new(html: &str, window: &gpui::Window) -> Option<Self> {
        use objc2::{MainThreadMarker, MainThreadOnly};

        let root = root(window)?;
        let frame = objc2_app_kit::NSView::initWithFrame(
            objc2_app_kit::NSView::alloc(MainThreadMarker::new()?),
            objc2_foundation::NSRect::ZERO,
        );
        frame.setClipsToBounds(true);
        // In the window before the web view: it asks for it.
        root.addSubview(&frame);
        let body = html.as_bytes().to_vec();
        let view = wry::WebViewBuilder::new()
            // Served from an address of its own, not as a string, so the page
            // has an origin: local storage and modules need one.
            .with_custom_protocol("lmkit".into(), move |_, _| {
                let mut response = wry::http::Response::new(body.clone().into());
                // Without its type the view takes the page for a download.
                response.headers_mut().insert(
                    wry::http::header::CONTENT_TYPE,
                    wry::http::HeaderValue::from_static("text/html; charset=utf-8"),
                );
                response
            })
            .with_url("lmkit://page/")
            .with_focused(false)
            .with_incognito(true)
            // The model wrote the page: it never gets the microphone or camera.
            .with_permission_handler(|_| wry::PermissionResponse::Deny)
            .with_new_window_req_handler(|_, _| wry::NewWindowResponse::Deny)
            .build_as_child(&Holder(&frame))
            .inspect_err(|_| frame.removeFromSuperview())
            .ok()?;
        Some(Self { view, frame })
    }

    /// Lay the page over `bounds`, showing only the `visible` part of it.
    fn place(
        &self,
        bounds: gpui::Bounds<gpui::Pixels>,
        visible: gpui::Bounds<gpui::Pixels>,
        covered: bool,
    ) {
        use objc2_foundation::{NSPoint, NSRect, NSSize};
        use wry::dpi::{LogicalPosition, LogicalSize};

        let (width, height) = (
            f32::from(visible.size.width),
            f32::from(visible.size.height),
        );
        let hidden = covered || width <= 0. || height <= 0.;
        self.frame.setHidden(hidden);
        // SAFETY: the superview is only read, on the main thread.
        let Some(root) = (unsafe { self.frame.superview() }) else {
            return;
        };
        if hidden {
            return;
        }
        let top = f64::from(f32::from(visible.origin.y));
        let y = if root.isFlipped() {
            top
        } else {
            root.bounds().size.height - top - f64::from(height)
        };
        self.frame.setFrame(NSRect::new(
            NSPoint::new(f64::from(f32::from(visible.origin.x)), y),
            NSSize::new(f64::from(width), f64::from(height)),
        ));
        // The whole page, placed so that the frame shows the right part.
        let _ = self.view.set_bounds(wry::Rect {
            position: LogicalPosition::new(
                f32::from(bounds.origin.x - visible.origin.x),
                f32::from(bounds.origin.y - visible.origin.y),
            )
            .into(),
            size: LogicalSize::new(f32::from(bounds.size.width), f32::from(bounds.size.height))
                .into(),
        });
    }
}

#[cfg(all(target_os = "macos", not(test)))]
impl Drop for Page {
    fn drop(&mut self) {
        // SAFETY: the superview is only read, on the main thread.
        let root = unsafe { self.frame.superview() };
        self.frame.removeFromSuperview();
        // Give the keyboard back to the app.
        if let Some(root) = root
            && let Some(window) = root.window()
        {
            window.makeFirstResponder(Some(&root));
        }
    }
}
