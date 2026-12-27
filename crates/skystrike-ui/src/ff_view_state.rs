//! View-local state wrapper and immediate-mode `egui` persistence bridge.
//!
//! Clean-room pure-Rust port of Freefall's `FreefallApp/ViewState.swift` and
//! `FreefallClient/UI/ViewState.swift`.
//!
//! In Freefall's SwiftUI codebase, `typealias ViewState<Value> = State<Value>`
//! provides a non-macro spelling of SwiftUI's `@State` property wrapper (working
//! around the macOS 27 SDK `@State` macro plugin missing from Command Line
//! Tools builds). Every Freefall view (`HistoryView`, `OnboardingView`,
//! `PopoverView`, `SettingsView`, `ShareView`, `ShortcutRecorder`, `DrawLayer`,
//! and `Overlay`) uses `@ViewState` to hold per-view local state across renders,
//! project two-way bindings into child controls, and invalidate the view when
//! state mutates.
//!
//! In pure-Rust `egui`, this module provides the idiomatic equivalent:
//! - [`ViewState<T>`]: value wrapper tracking mutation revisions and dirty flags,
//!   with change-checked updates (`set_if_changed`, `edit_if_changed`) suitable
//!   for immediate-mode UI loops.
//! - [`ViewBinding<'a, T>`]: mutable two-way binding mirroring SwiftUI's
//!   `$viewState` projected `Binding<Value>`.
//! - [`SharedViewState<T>`]: thread-safe `Arc<RwLock<ViewState<T>>>` handle for
//!   sharing view state with async tasks or callbacks without `unsafe`.
//! - [`ViewStateKey<T>`] and [`ViewStateScope`]: strongly typed `egui::Id` keys
//!   that persist `ViewState<T>` across immediate-mode frames in `egui::Context`
//!   data storage, releasing the context lock before running UI closures (so
//!   nested `egui` widgets never deadlock) and requesting a repaint only when a
//!   revision actually advances.

use std::fmt;
use std::hash::Hash;
use std::marker::PhantomData;
use std::ops::Deref;
use std::sync::Arc;

use egui::{Context, Id, Ui};
use parking_lot::RwLock;
use serde::{Deserialize, Serialize};

/// View-local state container mirroring SwiftUI's `State<Value>` / Freefall's
/// `ViewState<Value>`.
///
/// Tracks a monotonically advancing `revision` counter and a `dirty` flag so
/// callers can detect changes across immediate-mode `egui` frames without
/// redundant repaints or recomputations.
#[derive(Debug, Clone, PartialEq, Eq, Serialize, Deserialize)]
pub struct ViewState<T> {
    value: T,
    revision: u64,
    dirty: bool,
}

impl<T> ViewState<T> {
    /// Creates a clean `ViewState` initialized with `initial` at revision `0`.
    #[inline]
    pub const fn new(initial: T) -> Self {
        Self {
            value: initial,
            revision: 0,
            dirty: false,
        }
    }

    /// Borrows the wrapped value without altering revision or dirty state.
    #[inline]
    pub const fn get(&self) -> &T {
        &self.value
    }

    /// Returns a mutable reference to the wrapped value, advancing `revision`
    /// and marking the state dirty.
    ///
    /// For immediate-mode `egui` widgets that take `&mut T` every frame even
    /// when the user did not interact, prefer [`Self::edit_if_changed`] so
    /// unchanged frames do not trigger dirty flags or repaints.
    #[inline]
    pub fn get_mut(&mut self) -> &mut T {
        self.bump();
        &mut self.value
    }

    /// Unconditionally replaces the wrapped value, advancing `revision` and
    /// marking the state dirty.
    #[inline]
    pub fn set(&mut self, value: T) {
        self.value = value;
        self.bump();
    }

    /// Replaces the wrapped value, advances `revision`, marks dirty, and
    /// returns the previous value.
    #[inline]
    pub fn replace(&mut self, value: T) -> T {
        let prev = std::mem::replace(&mut self.value, value);
        self.bump();
        prev
    }

    /// Mutates the wrapped value in place through `f`, advancing `revision` and
    /// marking the state dirty.
    #[inline]
    pub fn update<R>(&mut self, f: impl FnOnce(&mut T) -> R) -> R {
        let out = f(&mut self.value);
        self.bump();
        out
    }

    /// Returns the number of committed mutations applied to this state.
    #[inline]
    pub const fn revision(&self) -> u64 {
        self.revision
    }

    /// Returns `true` if the state has been mutated since creation or the last
    /// [`Self::mark_clean`] / [`Self::take_dirty`] call.
    #[inline]
    pub const fn is_dirty(&self) -> bool {
        self.dirty
    }

    /// Clears the dirty flag without changing the value or revision.
    #[inline]
    pub fn mark_clean(&mut self) {
        self.dirty = false;
    }

    /// Returns the current dirty flag and resets it to `false`.
    #[inline]
    pub fn take_dirty(&mut self) -> bool {
        std::mem::replace(&mut self.dirty, false)
    }

    /// Consumes the wrapper and returns the underlying value.
    #[inline]
    pub fn into_inner(self) -> T {
        self.value
    }

    /// Projects a mutable two-way [`ViewBinding`] (analogous to SwiftUI's
    /// `$state` projected `Binding<Value>`).
    #[inline]
    pub fn binding(&mut self) -> ViewBinding<'_, T> {
        ViewBinding::new(self)
    }

    #[inline]
    fn bump(&mut self) {
        self.revision = self.revision.wrapping_add(1);
        self.dirty = true;
    }
}

impl<T: PartialEq> ViewState<T> {
    /// Replaces the wrapped value only if `value != *self.get()`.
    ///
    /// Returns `true` when the value changed (and `revision` / `dirty` were
    /// updated), or `false` when it was already equal.
    #[inline]
    pub fn set_if_changed(&mut self, value: T) -> bool {
        if self.value == value {
            return false;
        }
        self.set(value);
        true
    }

    /// Compares only the wrapped values, ignoring `revision` and `dirty`.
    #[inline]
    pub fn value_eq(&self, other: &Self) -> bool {
        self.value == other.value
    }
}

impl<T: Clone + PartialEq> ViewState<T> {
    /// Runs `f` on a scratch clone of the value and commits the result only if
    /// it differs from the current value.
    ///
    /// Returns `(closure_result, changed)`. Ideal for immediate-mode `egui`
    /// controls (`ui.checkbox`, `ui.text_edit_singleline`, `ui.slider`) where
    /// an unchanged frame should not bump revisions or request a repaint.
    #[inline]
    pub fn edit_if_changed<R>(&mut self, f: impl FnOnce(&mut T) -> R) -> (R, bool) {
        let mut candidate = self.value.clone();
        let out = f(&mut candidate);
        let changed = self.set_if_changed(candidate);
        (out, changed)
    }
}

impl<T: Default> ViewState<T> {
    /// Replaces the wrapped value with `T::default()`, advances `revision`,
    /// marks dirty, and returns the previous value.
    #[inline]
    pub fn take(&mut self) -> T {
        self.replace(T::default())
    }
}

impl<T: Copy> ViewState<T> {
    /// Returns a copy of the wrapped value.
    #[inline]
    pub const fn copied(&self) -> T {
        self.value
    }
}

impl ViewState<bool> {
    /// Flips the boolean value, advances `revision`, marks dirty, and returns
    /// the new value.
    #[inline]
    pub fn toggle(&mut self) -> bool {
        let next = !self.value;
        self.set(next);
        next
    }
}

impl<T: Default> Default for ViewState<T> {
    #[inline]
    fn default() -> Self {
        Self::new(T::default())
    }
}

impl<T> From<T> for ViewState<T> {
    #[inline]
    fn from(value: T) -> Self {
        Self::new(value)
    }
}

impl<T> Deref for ViewState<T> {
    type Target = T;

    #[inline]
    fn deref(&self) -> &Self::Target {
        &self.value
    }
}

impl<T> AsRef<T> for ViewState<T> {
    #[inline]
    fn as_ref(&self) -> &T {
        &self.value
    }
}

/// Mutable two-way binding into a [`ViewState<T>`], mirroring SwiftUI's
/// projected `$property` (`Binding<Value>`).
pub struct ViewBinding<'a, T> {
    state: &'a mut ViewState<T>,
}

impl<'a, T> ViewBinding<'a, T> {
    /// Wraps a mutable reference to a [`ViewState<T>`].
    #[inline]
    pub fn new(state: &'a mut ViewState<T>) -> Self {
        Self { state }
    }

    /// Borrows the bound value.
    #[inline]
    pub fn get(&self) -> &T {
        self.state.get()
    }

    /// Returns a mutable reference to the bound value, advancing `revision` and
    /// marking the underlying state dirty.
    #[inline]
    pub fn get_mut(&mut self) -> &mut T {
        self.state.get_mut()
    }

    /// Unconditionally replaces the bound value.
    #[inline]
    pub fn set(&mut self, value: T) {
        self.state.set(value);
    }

    /// Replaces the bound value and returns the previous value.
    #[inline]
    pub fn replace(&mut self, value: T) -> T {
        self.state.replace(value)
    }

    /// Mutates the bound value through `f` and advances `revision`.
    #[inline]
    pub fn update<R>(&mut self, f: impl FnOnce(&mut T) -> R) -> R {
        self.state.update(f)
    }

    /// Returns the underlying state's current revision counter.
    #[inline]
    pub fn revision(&self) -> u64 {
        self.state.revision()
    }

    /// Returns whether the underlying state is dirty.
    #[inline]
    pub fn is_dirty(&self) -> bool {
        self.state.is_dirty()
    }

    /// Marks the underlying state clean.
    #[inline]
    pub fn mark_clean(&mut self) {
        self.state.mark_clean();
    }
}

impl<T: PartialEq> ViewBinding<'_, T> {
    /// Updates the bound value only if it differs from the current value.
    #[inline]
    pub fn set_if_changed(&mut self, value: T) -> bool {
        self.state.set_if_changed(value)
    }
}

impl<T: Clone + PartialEq> ViewBinding<'_, T> {
    /// Runs `f` on a scratch clone and commits only when the value changes.
    #[inline]
    pub fn edit_if_changed<R>(&mut self, f: impl FnOnce(&mut T) -> R) -> (R, bool) {
        self.state.edit_if_changed(f)
    }
}

impl<T: Copy> ViewBinding<'_, T> {
    /// Returns a copy of the bound value.
    #[inline]
    pub fn copied(&self) -> T {
        self.state.copied()
    }
}

impl ViewBinding<'_, bool> {
    /// Flips the bound boolean and returns its new value.
    #[inline]
    pub fn toggle(&mut self) -> bool {
        self.state.toggle()
    }
}

impl<T> Deref for ViewBinding<'_, T> {
    type Target = T;

    #[inline]
    fn deref(&self) -> &Self::Target {
        self.state.get()
    }
}

impl<T> AsRef<T> for ViewBinding<'_, T> {
    #[inline]
    fn as_ref(&self) -> &T {
        self.state.get()
    }
}

impl<T: fmt::Debug> fmt::Debug for ViewBinding<'_, T> {
    fn fmt(&self, f: &mut fmt::Formatter<'_>) -> fmt::Result {
        f.debug_struct("ViewBinding")
            .field("state", &*self.state)
            .finish()
    }
}

/// Thread-safe, reference-counted handle to a [`ViewState<T>`].
///
/// Mirrors SwiftUI's reference-backed `@State` storage so UI views can share
/// local state safely with background tasks or event callbacks (for example,
/// Freefall's `OnboardingView` guide tasks or `ShortcutRecorder` monitors)
/// without `unsafe`.
pub struct SharedViewState<T> {
    inner: Arc<RwLock<ViewState<T>>>,
}

impl<T> SharedViewState<T> {
    /// Creates a new shared view state initialized with `initial`.
    #[inline]
    pub fn new(initial: T) -> Self {
        Self {
            inner: Arc::new(RwLock::new(ViewState::new(initial))),
        }
    }

    /// Reads the wrapped value under a shared lock.
    #[inline]
    pub fn read<R>(&self, f: impl FnOnce(&T) -> R) -> R {
        let guard = self.inner.read();
        f(guard.get())
    }

    /// Reads the full [`ViewState<T>`] metadata and value under a shared lock.
    #[inline]
    pub fn read_state<R>(&self, f: impl FnOnce(&ViewState<T>) -> R) -> R {
        let guard = self.inner.read();
        f(&guard)
    }

    /// Acquires an exclusive lock on the underlying [`ViewState<T>`].
    #[inline]
    pub fn write<R>(&self, f: impl FnOnce(&mut ViewState<T>) -> R) -> R {
        let mut guard = self.inner.write();
        f(&mut guard)
    }

    /// Unconditionally replaces the wrapped value.
    #[inline]
    pub fn set(&self, value: T) {
        self.inner.write().set(value);
    }

    /// Mutates the wrapped value through `f`, advancing `revision` and marking
    /// the state dirty.
    #[inline]
    pub fn update<R>(&self, f: impl FnOnce(&mut T) -> R) -> R {
        self.inner.write().update(f)
    }

    /// Returns the current revision counter.
    #[inline]
    pub fn revision(&self) -> u64 {
        self.inner.read().revision()
    }

    /// Returns `true` if the state is marked dirty.
    #[inline]
    pub fn is_dirty(&self) -> bool {
        self.inner.read().is_dirty()
    }

    /// Clears the dirty flag.
    #[inline]
    pub fn mark_clean(&self) {
        self.inner.write().mark_clean();
    }

    /// Returns the dirty flag and resets it to `false`.
    #[inline]
    pub fn take_dirty(&self) -> bool {
        self.inner.write().take_dirty()
    }
}

impl<T: Clone> SharedViewState<T> {
    /// Clones and returns the current value.
    #[inline]
    pub fn get_cloned(&self) -> T {
        self.inner.read().get().clone()
    }

    /// Clones and returns a snapshot of the full [`ViewState<T>`].
    #[inline]
    pub fn snapshot(&self) -> ViewState<T> {
        self.inner.read().clone()
    }
}

impl<T: Copy> SharedViewState<T> {
    /// Returns a copy of the current value.
    #[inline]
    pub fn copied(&self) -> T {
        self.inner.read().copied()
    }
}

impl<T: PartialEq> SharedViewState<T> {
    /// Replaces the value only if it differs from the current one.
    #[inline]
    pub fn set_if_changed(&self, value: T) -> bool {
        self.inner.write().set_if_changed(value)
    }
}

impl SharedViewState<bool> {
    /// Flips the boolean value and returns the new value.
    #[inline]
    pub fn toggle(&self) -> bool {
        self.inner.write().toggle()
    }
}

impl<T> Clone for SharedViewState<T> {
    #[inline]
    fn clone(&self) -> Self {
        Self {
            inner: Arc::clone(&self.inner),
        }
    }
}

impl<T: Default> Default for SharedViewState<T> {
    #[inline]
    fn default() -> Self {
        Self::new(T::default())
    }
}

impl<T> From<T> for SharedViewState<T> {
    #[inline]
    fn from(value: T) -> Self {
        Self::new(value)
    }
}

impl<T: fmt::Debug> fmt::Debug for SharedViewState<T> {
    fn fmt(&self, f: &mut fmt::Formatter<'_>) -> fmt::Result {
        let guard = self.inner.read();
        f.debug_struct("SharedViewState")
            .field("state", &*guard)
            .finish()
    }
}

/// Strongly typed `egui::Id` key for persisting a [`ViewState<T>`] across
/// immediate-mode frames inside `egui::Context` temporary data storage.
///
/// Always `Copy`, `Clone`, `Debug`, `PartialEq`, `Eq`, `Hash`, `Send`, and
/// `Sync`, regardless of `T`.
pub struct ViewStateKey<T> {
    id: Id,
    _marker: PhantomData<fn() -> T>,
}

impl<T> Copy for ViewStateKey<T> {}

impl<T> Clone for ViewStateKey<T> {
    #[inline]
    fn clone(&self) -> Self {
        *self
    }
}

impl<T> PartialEq for ViewStateKey<T> {
    #[inline]
    fn eq(&self, other: &Self) -> bool {
        self.id == other.id
    }
}

impl<T> Eq for ViewStateKey<T> {}

impl<T> Hash for ViewStateKey<T> {
    #[inline]
    fn hash<H: std::hash::Hasher>(&self, state: &mut H) {
        self.id.hash(state);
    }
}

impl<T> fmt::Debug for ViewStateKey<T> {
    fn fmt(&self, f: &mut fmt::Formatter<'_>) -> fmt::Result {
        f.debug_struct("ViewStateKey")
            .field("id", &self.id)
            .field("type", &std::any::type_name::<T>())
            .finish()
    }
}

impl<T> ViewStateKey<T> {
    /// Creates a typed key hashed from `source`.
    #[inline]
    pub fn new(source: impl Hash + std::fmt::Debug) -> Self {
        Self::from_id(Id::new(source))
    }

    /// Creates a typed key directly from an existing [`egui::Id`].
    #[inline]
    pub const fn from_id(id: Id) -> Self {
        Self {
            id,
            _marker: PhantomData,
        }
    }

    /// Derives a child key by combining this key's id with `salt`.
    #[inline]
    pub fn with_salt(self, salt: impl Hash + std::fmt::Debug) -> Self {
        Self::from_id(self.id.with(salt))
    }

    /// Returns the underlying [`egui::Id`].
    #[inline]
    pub const fn id(self) -> Id {
        self.id
    }
}

impl<T: 'static> ViewStateKey<T> {
    /// Removes any stored [`ViewState<T>`] for this key from `ctx`.
    #[inline]
    pub fn remove(self, ctx: &Context) {
        ctx.data_mut(|d| d.remove::<ViewState<T>>(self.id));
    }
}

impl<T: Clone + Send + Sync + 'static> ViewStateKey<T> {
    /// Loads the stored [`ViewState<T>`] from `ctx`, returning `None` if it has
    /// not yet been initialized.
    #[inline]
    pub fn load(self, ctx: &Context) -> Option<ViewState<T>> {
        ctx.data(|d| d.get_temp::<ViewState<T>>(self.id))
    }

    /// Loads the stored [`ViewState<T>`] from `ctx`, initializing and storing a
    /// fresh `ViewState::new(init())` on first access.
    #[inline]
    pub fn load_or_init(self, ctx: &Context, init: impl FnOnce() -> T) -> ViewState<T> {
        ctx.data_mut(|d| {
            d.get_temp_mut_or_insert_with(self.id, || ViewState::new(init()))
                .clone()
        })
    }

    /// Stores `state` into `ctx` under this key.
    #[inline]
    pub fn store(self, ctx: &Context, state: ViewState<T>) {
        ctx.data_mut(|d| d.insert_temp(self.id, state));
    }

    /// Stores `state` into `ctx` and requests a repaint if `state.is_dirty()`.
    #[inline]
    pub fn store_and_repaint(self, ctx: &Context, state: ViewState<T>) {
        let should_repaint = state.is_dirty();
        self.store(ctx, state);
        if should_repaint {
            ctx.request_repaint();
        }
    }

    /// Loads (or initializes) the state from `ctx`, invokes `f` with **no**
    /// `egui::Context` lock held (safe for rendering nested widgets), stores
    /// the updated state back, and calls `ctx.request_repaint()` if `revision`
    /// changed during `f`.
    pub fn update<R>(
        self,
        ctx: &Context,
        init: impl FnOnce() -> T,
        f: impl FnOnce(&mut ViewState<T>) -> R,
    ) -> R {
        let mut state = self.load_or_init(ctx, init);
        let before_rev = state.revision();
        let out = f(&mut state);
        let changed = state.revision() != before_rev;
        self.store(ctx, state);
        if changed {
            ctx.request_repaint();
        }
        out
    }

    /// Convenience helper returning just the current value, initializing with
    /// `init` if absent.
    #[inline]
    pub fn get_value(self, ctx: &Context, init: impl FnOnce() -> T) -> T {
        self.load_or_init(ctx, init).into_inner()
    }

    /// Replaces the stored value in `ctx` (creating a state entry if absent)
    /// and requests a repaint.
    pub fn set_value(self, ctx: &Context, value: T) {
        let mut state = self
            .load(ctx)
            .unwrap_or_else(|| ViewState::new(value.clone()));
        state.set(value);
        self.store(ctx, state);
        ctx.request_repaint();
    }

    /// Replaces the stored entry with a clean, revision-`0` `ViewState::new(value)`
    /// and requests a repaint.
    pub fn reset(self, ctx: &Context, value: T) {
        self.store(ctx, ViewState::new(value));
        ctx.request_repaint();
    }
}

impl<T: Default + Clone + Send + Sync + 'static> ViewStateKey<T> {
    /// Loads the stored [`ViewState<T>`] from `ctx`, initializing with
    /// `T::default()` on first access.
    #[inline]
    pub fn load_or_default(self, ctx: &Context) -> ViewState<T> {
        self.load_or_init(ctx, T::default)
    }

    /// Convenience wrapper around [`Self::update`] using `T::default()`.
    #[inline]
    pub fn update_default<R>(self, ctx: &Context, f: impl FnOnce(&mut ViewState<T>) -> R) -> R {
        self.update(ctx, T::default, f)
    }
}

impl<T: PartialEq + Clone + Send + Sync + 'static> ViewStateKey<T> {
    /// Updates the stored value in `ctx` only if it differs from the current
    /// value (or initializes it if absent). Requests a repaint only when the
    /// stored value changed or was newly inserted.
    pub fn set_value_if_changed(self, ctx: &Context, value: T) -> bool {
        match self.load(ctx) {
            Some(mut state) => {
                if state.set_if_changed(value) {
                    self.store(ctx, state);
                    ctx.request_repaint();
                    true
                } else {
                    false
                }
            }
            None => {
                let mut state = ViewState::new(value);
                state.bump();
                self.store(ctx, state);
                ctx.request_repaint();
                true
            }
        }
    }
}

/// Scoped namespace for deriving collision-free [`ViewStateKey<T>`]s belonging
/// to a single view or panel (analogous to multiple `@ViewState` properties on
/// one SwiftUI `View` struct).
#[derive(Debug, Clone, Copy, PartialEq, Eq, Hash)]
pub struct ViewStateScope {
    root: Id,
}

impl ViewStateScope {
    /// Creates a new scope from any hashable identifier (for example,
    /// `"ff_history"` or `"ff_settings"`).
    #[inline]
    pub fn new(scope: impl Hash + std::fmt::Debug) -> Self {
        Self::from_id(Id::new(scope))
    }

    /// Creates a new scope directly from an [`egui::Id`].
    #[inline]
    pub const fn from_id(root: Id) -> Self {
        Self { root }
    }

    /// Creates a scope anchored to the current `egui::Ui`'s id.
    #[inline]
    pub fn from_ui(ui: &Ui) -> Self {
        Self::from_id(ui.id())
    }

    /// Returns the underlying scope [`egui::Id`].
    #[inline]
    pub const fn id(self) -> Id {
        self.root
    }

    /// Derives a nested sub-scope by mixing in `salt`.
    #[inline]
    pub fn child(self, salt: impl Hash + std::fmt::Debug) -> Self {
        Self::from_id(self.root.with(salt))
    }

    /// Derives a typed [`ViewStateKey<T>`] for a named field within this scope.
    #[inline]
    pub fn key<T>(self, field: impl Hash + std::fmt::Debug) -> ViewStateKey<T> {
        ViewStateKey::from_id(self.root.with(field))
    }
}

/// Immediate-mode helper that loads a field's [`ViewState<T>`] scoped to
/// `ui.id().with(field)`, invokes `f(ui, &mut state)` with no `egui::Context`
/// lock held, stores the state back, and requests a repaint if its revision
/// changed.
#[inline]
pub fn use_view_state<T, R>(
    ui: &mut Ui,
    field: impl Hash + std::fmt::Debug,
    init: impl FnOnce() -> T,
    f: impl FnOnce(&mut Ui, &mut ViewState<T>) -> R,
) -> R
where
    T: Clone + Send + Sync + 'static,
{
    let ctx = ui.ctx().clone();
    let key: ViewStateKey<T> = ViewStateScope::from_ui(ui).key(field);
    let mut state = key.load_or_init(&ctx, init);
    let before_rev = state.revision();
    let out = f(ui, &mut state);
    let changed = state.revision() != before_rev;
    key.store(&ctx, state);
    if changed {
        ctx.request_repaint();
    }
    out
}

/// Immediate-mode helper identical to [`use_view_state`] using `T::default()`
/// as the initializer.
#[inline]
pub fn use_view_state_default<T, R>(
    ui: &mut Ui,
    field: impl Hash + std::fmt::Debug,
    f: impl FnOnce(&mut Ui, &mut ViewState<T>) -> R,
) -> R
where
    T: Default + Clone + Send + Sync + 'static,
{
    use_view_state(ui, field, T::default, f)
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn view_state_lifecycle_and_dirty_tracking() {
        let mut s = ViewState::new(String::from("hello"));
        assert_eq!(s.get(), "hello");
        assert_eq!(&*s, "hello");
        assert_eq!(s.as_ref(), "hello");
        assert_eq!(s.revision(), 0);
        assert!(!s.is_dirty());

        // set_if_changed with equal value is a no-op
        assert!(!s.set_if_changed(String::from("hello")));
        assert_eq!(s.revision(), 0);
        assert!(!s.is_dirty());

        // set_if_changed with distinct value bumps revision and sets dirty
        assert!(s.set_if_changed(String::from("world")));
        assert_eq!(s.get(), "world");
        assert_eq!(s.revision(), 1);
        assert!(s.is_dirty());

        // take_dirty clears flag
        assert!(s.take_dirty());
        assert!(!s.is_dirty());
        assert!(!s.take_dirty());

        // replace returns previous value and marks dirty
        let prev = s.replace(String::from("skystrike"));
        assert_eq!(prev, "world");
        assert_eq!(s.get(), "skystrike");
        assert_eq!(s.revision(), 2);
        assert!(s.is_dirty());

        s.mark_clean();
        assert!(!s.is_dirty());

        // take replaces with Default::default()
        let taken = s.take();
        assert_eq!(taken, "skystrike");
        assert_eq!(s.get(), "");
        assert_eq!(s.revision(), 3);
        assert!(s.is_dirty());

        assert_eq!(s.into_inner(), "");
    }

    #[test]
    fn view_state_edit_if_changed_skips_redundant_bumps() {
        let mut s = ViewState::new(vec![1_i32, 2, 3]);
        let (len, changed) = s.edit_if_changed(|v| v.len());
        assert_eq!(len, 3);
        assert!(!changed);
        assert_eq!(s.revision(), 0);
        assert!(!s.is_dirty());

        let (len2, changed2) = s.edit_if_changed(|v| {
            v.push(4);
            v.len()
        });
        assert_eq!(len2, 4);
        assert!(changed2);
        assert_eq!(s.revision(), 1);
        assert!(s.is_dirty());
        assert_eq!(s.get(), &[1, 2, 3, 4]);
    }

    #[test]
    fn view_state_bool_toggle_and_value_eq() {
        let mut a = ViewState::new(false);
        assert!(!a.copied());
        assert!(a.toggle());
        assert!(a.copied());
        assert_eq!(a.revision(), 1);
        assert!(!a.toggle());
        assert_eq!(a.revision(), 2);

        let b = ViewState::new(false);
        assert!(a.value_eq(&b));
        assert_ne!(a, b); // different revision / dirty state
    }

    #[test]
    fn view_state_serde_roundtrip() {
        let mut s = ViewState::new(Some("task-42".to_string()));
        s.set(Some("task-99".to_string()));
        let json = serde_json::to_string(&s).expect("serialize ViewState");
        let back: ViewState<Option<String>> =
            serde_json::from_str(&json).expect("deserialize ViewState");
        assert_eq!(back, s);
    }

    #[test]
    fn view_binding_two_way_mutations() {
        let mut query = ViewState::from(String::new());
        {
            let mut binding = query.binding();
            assert_eq!(binding.get(), "");
            assert!(!binding.set_if_changed(String::new()));
            assert!(binding.set_if_changed(String::from("open mail")));
            binding.update(|q| q.push('!'));
            assert_eq!(binding.revision(), 2);
            assert!(binding.is_dirty());
            let prev = binding.replace(String::from("done"));
            assert_eq!(prev, "open mail!");
        }
        assert_eq!(query.get(), "done");
        assert_eq!(query.revision(), 3);

        let mut flag = ViewState::new(false);
        {
            let mut b = flag.binding();
            assert!(b.toggle());
            assert!(b.copied());
            b.mark_clean();
            assert!(!b.is_dirty());
        }
        assert!(flag.copied());
        assert!(!flag.is_dirty());
    }

    #[test]
    fn shared_view_state_clones_and_syncs_across_handles() {
        let s1 = SharedViewState::new(false);
        let s2 = s1.clone();

        assert!(!s1.copied());
        assert_eq!(s1.revision(), 0);

        assert!(s2.toggle());
        assert!(s1.copied());
        assert_eq!(s1.revision(), 1);
        assert!(s1.is_dirty());
        assert!(s1.take_dirty());
        assert!(!s2.is_dirty());

        assert!(!s1.set_if_changed(true));
        assert_eq!(s2.revision(), 1);
        assert!(s1.set_if_changed(false));
        assert_eq!(s2.revision(), 2);
        assert_eq!(s2.snapshot().get(), &false);

        let str_state = SharedViewState::from(String::from("init"));
        str_state.update(|s| s.push_str("-ok"));
        assert_eq!(str_state.get_cloned(), "init-ok");
        assert_eq!(str_state.read(String::len), 7);
    }

    #[test]
    fn view_state_key_persists_in_egui_context_and_isolates_types() {
        let ctx = Context::default();
        let scope = ViewStateScope::new("ff_history_view");
        let query_key: ViewStateKey<String> = scope.key("query");
        let hover_key: ViewStateKey<bool> = scope.key("hover");
        // Same Id, different type — egui::IdTypeMap keeps them independent.
        let same_id_num: ViewStateKey<u32> = ViewStateKey::from_id(query_key.id());

        assert!(query_key.load(&ctx).is_none());

        let mut init_calls = 0;
        let q1 = query_key.load_or_init(&ctx, || {
            init_calls += 1;
            String::from("default")
        });
        assert_eq!(q1.get(), "default");
        assert_eq!(init_calls, 1);

        // Second load_or_init must not re-run initializer.
        let q2 = query_key.load_or_init(&ctx, || {
            init_calls += 1;
            String::from("should-not-run")
        });
        assert_eq!(q2.get(), "default");
        assert_eq!(init_calls, 1);

        // set_value_if_changed updates and detects no-op
        assert!(!query_key.set_value_if_changed(&ctx, String::from("default")));
        assert!(query_key.set_value_if_changed(&ctx, String::from("invoice")));
        assert_eq!(query_key.get_value(&ctx, String::new), "invoice");

        // Independent key & same-id different-type key do not collide
        assert!(!hover_key.get_value(&ctx, || false));
        hover_key.set_value(&ctx, true);
        assert!(hover_key.get_value(&ctx, || false));

        same_id_num.set_value(&ctx, 77);
        assert_eq!(same_id_num.get_value(&ctx, || 0), 77);
        assert_eq!(query_key.get_value(&ctx, String::new), "invoice");

        // Reset restores revision 0 and clean flag
        query_key.reset(&ctx, String::from("clean"));
        let reset_state = query_key.load(&ctx).expect("present after reset");
        assert_eq!(reset_state.get(), "clean");
        assert_eq!(reset_state.revision(), 0);
        assert!(!reset_state.is_dirty());

        // Remove drops the entry
        query_key.remove(&ctx);
        assert!(query_key.load(&ctx).is_none());
    }

    #[test]
    fn use_view_state_renders_egui_widgets_without_deadlock_across_frames() {
        let ctx = Context::default();
        let mut observed_revs = Vec::new();

        for frame in 0..3_u32 {
            let mut out = ctx.run_ui(egui::RawInput::default(), |ui| {
                let rev = use_view_state(
                    ui,
                    "query",
                    || String::from("initial"),
                    |ui, state| {
                        // Render a real egui widget inside the closure while no
                        // Context lock is held (verifies deadlock freedom).
                        let (_resp, _changed) =
                            state.edit_if_changed(|text| ui.text_edit_singleline(text));
                        if frame == 1 {
                            state.set_if_changed(String::from("edited-frame-1"));
                        }
                        state.revision()
                    },
                );
                observed_revs.push(rev);

                use_view_state_default::<bool, _>(ui, "launch_at_login", |ui, flag| {
                    let (_resp, _changed) =
                        flag.edit_if_changed(|checked| ui.checkbox(checked, "Launch at login"));
                });
            });
            out.textures_delta.clear();
        }

        // Frame 0: unchanged (rev 0), Frame 1: mutated (rev 1), Frame 2: persists (rev 1)
        assert_eq!(observed_revs, vec![0, 1, 1]);
    }

    #[test]
    fn view_state_scope_child_isolates_sibling_keys() {
        let ctx = Context::default();
        let root = ViewStateScope::new("ff_settings");
        let row_a = root.child("row_a").key::<bool>("expanded");
        let row_b = root.child("row_b").key::<bool>("expanded");

        assert_ne!(row_a, row_b);
        row_a.set_value(&ctx, true);
        assert!(row_a.get_value(&ctx, || false));
        assert!(!row_b.get_value(&ctx, || false));
    }
}
