# Engineering Digest

A weekly digest of software engineering, AI coding and security news. It runs on your own machine: every day it collects new articles from a short list of RSS and Atom feeds, and once a week it ranks them for relevance (with Claude, or with keywords when there's no API key) and writes an HTML digest. Each item has a headline that sums it up, a short summary, why it matters, and a link to the source. A slow week gives a short digest; a busy week gives a longer one.

**Status:** in development. It collects, ranks and writes the digest, and can run on a daily schedule.

## Running it

You need [uv](https://docs.astral.sh/uv/). From a clone of this repo:

```bash
uv sync
uv run engineering-digest init
```

`init` creates the database in `data/`, and `config/local.yaml` and `.env` from their examples. To rank and summarize with Claude, put an Anthropic API key in `.env`; without one, the digest is ranked by keywords and shows each feed's own text.

| Command | What it does |
|---|---|
| `run` | Collects, then writes the digest if one is due. This is what the schedule runs. |
| `collect` | Fetches every enabled source and stores its new articles. |
| `digest` | Writes the digest if one is due. `--force` writes one anyway, `--no-llm` sends no LLM requests, and `--dry-run` says how many items would be selected, without summaries or a file. |

A digest is due once `digest_interval_days` (7 by default, in `config/preferences.yaml`) have passed since the last one. It covers the articles since the last digest, at most 21 days of them, so a run after a week away catches up. Digests are written to `data/digests/YYYY-MM-DD.html`, and each run is recorded in the `runs` table of `data/digest.db`.

## Running it every day

Collection has to run daily, because many feeds keep only their latest 10 to 50 entries. Schedule `run` once a day; it writes the digest only when one is due. Only one run works at a time; a run that finds another in progress exits without doing anything.

### Windows (Task Scheduler)

Task Scheduler is set up from PowerShell; these cmdlets have no Git Bash equivalent. Replace the path with your clone's, and run this on one line:

```powershell
Register-ScheduledTask -TaskName "Engineering Digest" -Action (New-ScheduledTaskAction -Execute (Get-Command uv).Source -Argument "run --directory C:\path\to\engineering-digest engineering-digest run") -Trigger (New-ScheduledTaskTrigger -Daily -At 9am) -Settings (New-ScheduledTaskSettingsSet -StartWhenAvailable -MultipleInstances IgnoreNew)
```

It runs daily at 09:00 while you're signed in, so no password is stored. If the computer is off or you're signed out at 09:00, it runs as soon as it can afterwards. To see the last run and its result (0 is success):

```powershell
Get-ScheduledTaskInfo -TaskName "Engineering Digest"
```

### Linux (systemd)

A user timer. `Persistent=true` runs a missed run at the next boot. Create `~/.config/systemd/user/engineering-digest.service`, with your clone's path:

```ini
[Unit]
Description=Engineering Digest daily run

[Service]
Type=oneshot
WorkingDirectory=%h/engineering-digest
ExecStart=%h/.local/bin/uv run engineering-digest run
```

and `~/.config/systemd/user/engineering-digest.timer`:

```ini
[Unit]
Description=Run Engineering Digest daily

[Timer]
OnCalendar=*-*-* 09:00
Persistent=true

[Install]
WantedBy=timers.target
```

Then `systemctl --user enable --now engineering-digest.timer`. User timers run only while you're logged in, unless you run `loginctl enable-linger`.

### Linux or macOS (cron)

cron skips a run the machine was off for, so a digest can come a day or more late. Add this with `crontab -e`, using the full path to uv, since cron's `PATH` is minimal:

```text
0 9 * * * cd /path/to/engineering-digest && $HOME/.local/bin/uv run engineering-digest run
```

### macOS (launchd)

launchd runs a missed run when the Mac wakes from sleep, though not after it was shut down. Create `~/Library/LaunchAgents/engineering-digest.plist`, with your paths:

```xml
<?xml version="1.0" encoding="UTF-8"?>
<!DOCTYPE plist PUBLIC "-//Apple//DTD PLIST 1.0//EN" "http://www.apple.com/DTDs/PropertyList-1.0.dtd">
<plist version="1.0">
<dict>
  <key>Label</key>
  <string>engineering-digest</string>
  <key>ProgramArguments</key>
  <array>
    <string>/Users/you/.local/bin/uv</string>
    <string>run</string>
    <string>--directory</string>
    <string>/Users/you/engineering-digest</string>
    <string>engineering-digest</string>
    <string>run</string>
  </array>
  <key>StartCalendarInterval</key>
  <dict>
    <key>Hour</key>
    <integer>9</integer>
    <key>Minute</key>
    <integer>0</integer>
  </dict>
</dict>
</plist>
```

Then `launchctl bootstrap gui/$(id -u) ~/Library/LaunchAgents/engineering-digest.plist`.
