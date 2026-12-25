---
name: agentic-browser
description: Autonomous, semantic browser navigation capabilities for dynamic DOM analysis, element interaction, file uploads, quiz solving, and data extraction via CDP.
---
# Skill: agentic-browser

Autonomous, semantic browser navigation capabilities for dynamic DOM analysis, element interaction, file uploads, quiz solving, and data extraction using an existing browser session via Chrome DevTools Protocol (CDP).

## Triggers
"browse", "navigate", "extract from web", "interact with browser", "upload file to browser", "fix browser viewport", "step-fill", "goto", "screenshot", "scroll", "wait-quiz", "select option", "type answer"

## Browser Connectivity & Automatic Launch
The tool checks connectivity on port `9222` before executing any commands and connects immediately when reachable.

The verified working mechanism for authenticated sites (e.g. Google Play Console) is a **debuggable Google Chrome that reuses the user's existing logins via tokens/cookies from the default user profile**:

1. A dedicated CDP profile directory `$HOME/.config/chrome-cdp` is a **copy** of the default Chrome profile (`$HOME/.config/google-chrome`, caches excluded). The copy carries over cookies, session tokens and saved logins, while avoiding `Singleton*` lock contention with the user's own running Chrome (which keeps using the original profile).
2. Chrome is launched with `--remote-debugging-port=9222 --remote-allow-origins='*' --user-data-dir=$HOME/.config/chrome-cdp`.
3. Only stale instances of *this debug profile* are killed on relaunch (`pkill -f -- --user-data-dir=...`), never the user's main browser windows.

Yandex Browser remains a fallback: same port, but its debug profile (`$HOME/.config/yandex-browser-debug-profile`) is a symlink farm onto `$HOME/.config/yandex-browser` instead of a copy.

The canonical launcher is `scripts/ensure-cdp.sh` — a standalone, harness-agnostic script any harness (bash, python, node, omp, smolagents) can call to bring the browser up:

```bash
bash ~/.agents/skills/agentic-browser/scripts/ensure-cdp.sh   # exit 0 = CDP up
```

It picks the Chrome executable first, seeds/repairs the debug profile from the matching default profile (copy for Chrome, symlink farm for Yandex), kills only stale debug-profile instances, launches detached (setsid + nohup, new session) with stdio suppressed so it outlives the caller's process group, and polls port 9222 until it responds (status to stderr, exit code is the result). `scripts/agent.js` calls the same script automatically when port 9222 is unreachable. Supervised services registered as `chrome-cdp` may exit between sessions; rerun the script — the profile survives, and previously opened console tabs can be re-adopted.

### Adopting the debug browser from eval (`browser` helper)
```js
const tabs = await browser.targets({ app: 'http://127.0.0.1:9222' });
const tab = await browser.open({ name: 'pc', app: 'http://127.0.0.1:9222', target: 'Play Console' });
```
`target` is a URL/title substring of an existing page; this adopts real user tabs (with their logins) instead of opening a cookieless headless tab.

### Optional Manual Verification
You can verify the debug endpoint at any time with:
```bash
curl -s http://127.0.0.1:9222/json/version
```

---

## Execution
Run commands via:
```bash
node ~/.agents/skills/agentic-browser/scripts/agent.js [options] <command> [arguments...]
```

### Global Target Options
Filter the target tab before executing commands:
- `--url=<substring>`: Target tab matching URL substring (e.g. `--url=publishing`, `--url=avito`).
- `--tab=<index>`: Target tab by zero-based index (e.g. `--tab=1`, `--tab=2`).

---

## Commands

### 1. Tab & Viewport Management
- `tabs`
  List all open browser tabs with their index, title, and current URL.
- `goto <url>` (or `navigate <url>`)
  Navigates the active tab to the specified URL (auto-prefixes `https://` if protocol omitted) and waits for network idle.
- `screenshot [filePath]`
  Captures a screenshot of the active tab. Defaults to `~/Pictures/screenshot_<timestamp>.png` (or `/tmp/`).
- `reset-viewport` (or `fix-viewport`)
  Clears CDP device metrics and viewport emulation (`Emulation.clearDeviceMetricsOverride`), restoring the browser's native full-window desktop resolution (fixes 800×600 shrinking).

### 2. Inspection & Mapping
- `map`
  Generates a semantic map of actionable elements (`button`, `a`, `input`, `textarea`, `select`, `role="button"`, `debug-id`, `data-marker`, etc.) on the target page.
- `text [selector]`
  Extracts `innerText` from the entire page or a specific CSS selector.
- `wait <textOrSelector> [timeoutMs]`
  Waits for specific text or a DOM selector to become available (default 30s timeout).
- `errors` (or `check-errors`)
  Scans the page for active validation errors, error banners, and alert dialogs (e.g. `[data-marker*="error"]`, `.error`, `[role="alert"]`), returning counts and error messages.

### 3. User Interactions & Form Filling
- `input <target> <value>` *(Step-fill by default)*
  Finds the target input, textarea, or form field, scrolls into view, focuses, clears existing text, and types the value **symbol by symbol** with realistic keystroke delays (25-35ms) and event dispatching (`input`, `change`, `blur`). Fully compatible with React controlled components, Vue, Angular, autocomplete suggestions, and masked inputs.
- `step-fill <target> <value>` (or `step_fill`)
  Explicit alias for `input` with symbol-by-symbol entry.
- `click <target>`
  Robust click matching by visible text, `data-marker` (e.g. `item-edit/button-next`, `geo/undefined/custom-option(0)`), `aria-label`, `debug-id`, or placeholder. Automatically scrolls into view, activates radio/checkbox states, and clicks associated labels or buttons.
- `select-option <target> <option>` (or `select-dropdown`)
  Selects an option by value or text from standard HTML `<select>` elements or clicks custom dropdown triggers and selects matching options from popup listboxes/menus.
- `scroll [down|up|top|bottom|<selector>]`
  Smoothly scrolls the page up/down, to the top/bottom, or scrolls a specific element into view.
- `upload <file1> [file2... | directory]`
  Uploads one or more files to `<input type="file">`. Supports individual files, comma-separated lists, and directories (automatically finds all image/document files in the folder).

### 4. Quiz & Assessment Automation (QuizMaster)
- `wait-quiz [previous_question]`
  Waits in blocking mode for a quiz question to render or update, returning structured JSON with question text, type (`choice` or `open_ended`), options, and URL.
- `select <target>`
  Non-intrusively selects a radio button, checkbox, or option button without submitting.
- `type <text> [delay_ms]`
  Types into open input fields or Monaco code editors with simulated human keystroke delay (~200ms/char default) and tab-based indentation.
- `type-file <file_path> [delay_ms]`
  Reads code/text from a file and types it with natural typing delay into the active code editor or textarea.

### 5. Advanced Automation
- `eval "<code>"`
  Executes arbitrary JavaScript within the target tab context and outputs the evaluated result as JSON.
