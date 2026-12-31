# Mockup tags

In a Playground HTML page with `<meta name="bawthub-styles" content="app">`, `<bh-…>` tags are drawn as BawtHub's own components, with the real bots' icons and colours. Write markup by hand only for the part that is new. Tags don't work in inline `html-card` fences.

```html
<meta name="bawthub-styles" content="app">
<bh-page note="Adds a restart warning.">
  <bh-top-bar route="/tools/settings"/>
  <main class="p-4 space-y-3">
    <bh-state name="Before"><bh-row label="Voice"><bh-select options="Alloy|Shimmer" value="Shimmer"/></bh-row></bh-state>
    <bh-state name="After"><bh-row label="Voice" warning="Restarts the bot"><bh-select options="Alloy|Shimmer" value="Shimmer"/></bh-row></bh-state>
  </main>
</bh-page>
```

| Tag | Attributes and content |
|---|---|
| `<bh-page>` | `note`, `title` (Playground already shows the artifact's title, so usually omit it), `only="phone"` or `"desktop"`. Shows its content in a 390 and a 1440 frame. Content outside a `<bh-state>` appears in every state. Your own `<style>` works above or inside it; markup and scripts must be inside. |
| `<bh-state>` | `name`. Inside `<bh-page>`; two or more get a picker. |
| `<bh-top-bar>` | `route`: the page whose section is lit. States on different pages each need their own. |
| `<bh-composer>` | `bot`, `context="84k of 200k"` (the context ring; without it there is none, as before a first reply); content is the draft. Pin it as the app does: wrap it in `<div class="fixed inset-x-0 bottom-0">`, with no padding (it brings its own margin). |
| `<bh-message>` | `from="user"` or a bot slug, `model`, `seconds`, `streaming`; content is Markdown |
| `<bh-tool-card>` | `tool`, one of `command` / `file` / `args` (JSON), `seconds`, `status="running"` or `"failed"`, `view="expanded"` or `"minimal"`; content is the output |
| `<bh-bot-chip>` | `bot`, `name`, `in-turn`, `size` (xs sm md inline row card hero), `variant` (tint outline solid plain) |
| `<bh-select>` | `bot` for the bot picker, else `options="A\|B"` and `value`; `placeholder`, `label`, `size` (sm md), `disabled`, `error` |
| `<bh-row>` | `label`, `description`, `warning`; content is the control |
| `<bh-switch>` | `label`, `on` |
| `<bh-button>` | `variant` (primary secondary ghost danger warning accent icon), `size` (sm md lg), `loading`, `disabled`; content is the label |
| `<bh-badge>` | `tone` (good warn bad neutral stale info), `size` (sm md); content is the label |

- `id`, `class`, `style`, `data-*`, `aria-*` and `on*` land on the drawn component, so your page's script can reach it.
- Write class names out in full in scripts: `up ? "mt-2" : "mb-2"`. One built from parts, such as `${side}-2`, gets no style.
- A mistyped tag or value shows a red note in its place.
- Drawings are still pictures: `<bh-select>` shows the closed control, not its menu, and the desktop frame leaves room for the bot rail without drawing it. `<bh-message>` replies have less space under the bot's name and fewer actions and details below than real ones, so don't judge that layout from them.
- Something used often has no tag? Add it in `frontend/src/app/mockupTags/tags.tsx`, by mapping attributes onto the real component.

## Avatars and whole screens

There is no avatar tag: an avatar is a picture taken from the real viewer. Never write a renderer or lighting for one, and never build your own test setup. Use the installation's own ready-made pictures (not included in this install) if it has them; otherwise open the app's own avatar page in a browser and use a screenshot of it.

- The picture works anywhere in the page, inside `<bh-page>` too. Keep the picture's own width, or add `max-width:100%`.
- For the right picture in each `<bh-page>` frame, put the phone one in `<div class="relative sm:hidden">` and the desktop one in `<div class="relative hidden sm:block">`. This pair is fine for pictures. Add your new control to each, placed with `absolute`.
