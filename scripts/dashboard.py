"""Terminal dashboard: ask about players, compare them, rank a position, check your lineup.

Usage: python scripts/dashboard.py                    (interactive, next unplayed week)
       python scripts/dashboard.py --week 15
       python scripts/dashboard.py "gibbs" "top wr 10"  (run commands, then exit)

Commands (type `help` inside):
  <name>             player card: projection range, matchup, recent games
  <name> vs <name>   side-by-side comparison (also: compare a, b)
  top [pos] [n]      rankings, e.g. `top wr 15` or `top 30`
  lineup             your lineup.yaml with suggested swaps
  week <n>           switch weeks (played weeks show actual points)
"""
import argparse
import re
import sys

import pandas as pd
import yaml
from prompt_toolkit import PromptSession
from prompt_toolkit.completion import Completer, Completion
from prompt_toolkit.formatted_text import HTML
from rich import box
from rich.console import Console, Group
from rich.panel import Panel
from rich.table import Table
from rich.text import Text

import _bootstrap  # noqa: F401  (puts src/ on the path)
from fantasy_projector import db, players
from fantasy_projector import notes as manual_notes
from fantasy_projector.config import POSITIONS, ROOT, SEASON
from fantasy_projector.models.matchup import MatchupModel
from my_lineup import notes as status_flags
from player_menu import LOG_COLUMNS, PCT_COLUMNS, matchup_lines

POS_COLOR = {"QB": "magenta", "RB": "green", "WR": "cyan", "TE": "yellow"}
SPARK = "▁▂▃▄▅▆▇█"
console = Console()


def spark(values: list[float]) -> str:
    if not values:
        return ""
    hi = max(max(values), 1)
    return "".join(SPARK[min(int(v / hi * (len(SPARK) - 1)), len(SPARK) - 1)] for v in values)


def range_bar(floor: float, proj: float, ceiling: float, scale: float, width: int = 36) -> Text:
    """floor ━━━●━━━ ceiling drawn on a 0..scale axis."""
    pos = lambda v: max(0, min(width - 1, round(v / scale * (width - 1))))  # noqa: E731
    f, p, c = pos(floor), pos(proj), pos(ceiling)
    bar = Text(" " * f, style="dim")
    bar.append("━" * (p - f), style="red3")
    bar.append("●", style="bold white")
    bar.append("━" * max(c - p, 0), style="green3")
    bar.append(" " * (width - 1 - c))
    return bar


def missed_summary(missed: dict[int, str]) -> str:
    """{1: 'did not play', 2: 'did not play', 14: 'bye'} -> 'wk 1-2 (did not play), wk 14 (bye)'."""
    parts = []
    for why in dict.fromkeys(missed.values()):
        weeks = sorted(w for w, r in missed.items() if r == why)
        runs, start = [], weeks[0]
        for a, b in zip(weeks, weeks[1:] + [None]):
            if b != a + 1:
                runs.append(str(start) if start == a else f"{start}-{a}")
                start = b
        parts.append(f"wk {', '.join(runs)} ({why})")
    return ", ".join(parts)


def fmt(v, digits: int = 1) -> str:
    return "-" if v is None or pd.isna(v) else f"{v:.{digits}f}"


COMMANDS = {"lineup": "your lineup.yaml", "top ": "rankings, e.g. top wr 10",
            "week ": "switch weeks, e.g. week 15", "compare ": "compare a, b",
            "help": "list commands", "q": "quit"}


class NameCompleter(Completer):
    """Suggests player names as you type: every typed word must appear in the name, so
    'har wal' finds Harrison Wallace III. Works after 'vs' or a comma for comparisons."""

    def __init__(self, dash: "Dashboard", limit: int = 10):
        self.dash, self.limit = dash, limit

    def get_completions(self, document, complete_event):
        text = document.text_before_cursor
        # complete only the part after the last "vs" / comma (comparisons)
        parts = re.split(r"(\s+vs\.?\s+|,\s*|^compare\s+)", text, flags=re.I)
        segment = parts[-1]
        if len(parts) == 1:  # first word could be a command
            for cmd, meta in COMMANDS.items():
                if segment and cmd.startswith(segment.lower()) and cmd.strip() != segment.lower():
                    yield Completion(cmd, start_position=-len(segment), display_meta=meta)
            if re.match(r"(top|week|help|lineup|q$)", segment.lower()):
                return
        words = [players._norm(w) for w in segment.split() if players._norm(w)]
        if not words or len(words[0]) < 2:
            return
        shown = 0
        for name, norm_words, meta in self.dash.name_index():
            # each typed word must start one of the name's words ("wal" -> "wallace")
            if all(any(n.startswith(w) for n in norm_words) for w in words):
                yield Completion(name, start_position=-len(segment), display_meta=meta)
                shown += 1
                if shown >= self.limit:
                    return


class Dashboard:
    def __init__(self, season: int, week: int | None):
        self.season = season
        self.interactive = True
        self.conn = db.get_conn()
        last = db.read_sql(self.conn, "SELECT MAX(week) AS w FROM player_games WHERE season = ?",
                           [season])["w"].iloc[0]
        if last is None:
            raise SystemExit("No data loaded. Run scripts/load_season.py first.")
        self.last_played = int(last)
        with console.status("Building features..."):
            self.model = MatchupModel(self.conn, season)
        self._weeks: dict[int, pd.DataFrame] = {}
        self._names: dict[int, list] = {}
        self.set_week(week or self.last_played + 1)

    # ---------- data ----------
    def set_week(self, week: int) -> None:
        if week not in self._weeks:
            with console.status(f"Projecting week {week}..."):
                proj = manual_notes.apply(self.model.project_with_range(week), week)
                rows = self.model.frame[self.model.frame["week"] == week]
                cols = ["player_id", "projection", "matchup_adj", "vacated_adj", "floor",
                        "ceiling", "model_projection", "note"]
                df = rows.merge(proj[[c for c in cols if c in proj]], on="player_id", how="left")
                df = df[df["projection"].notna()].copy()
                df["pos_rank"] = df.groupby("position")["projection"].rank(
                    ascending=False, method="first").astype(int)
                self._weeks[week] = df
        self.week = week
        self.played = week <= self.last_played

    @property
    def wk(self) -> pd.DataFrame:
        return self._weeks[self.week]

    def find(self, query: str) -> pd.Series | None:
        matches = players.search(self.conn, query, self.season)
        if matches.empty:
            console.print(f"[red]No player matches '{query}'.[/]")
            return None
        if len(matches) == 1:
            return matches.iloc[0]
        exact = matches[matches["player_name"].map(players._norm) == players._norm(query)]
        if len(exact) == 1:
            return exact.iloc[0]
        # prefer players with a role this week when the search is ambiguous
        active = matches[matches["player_id"].isin(self.wk["player_id"])]
        if len(active) == 1:
            return active.iloc[0]
        if len(matches) > 25:
            console.print(f"[yellow]{len(matches)} matches for '{query}'; type more of the name.[/]")
            return None
        if not self.interactive and not active.empty:
            # one-shot mode can't ask: take the highest-projected match and say so
            proj = self.wk.set_index("player_id")["projection"]
            best = active.loc[active["player_id"].map(proj).idxmax()]
            others = ", ".join(n for n in matches["player_name"] if n != best.player_name)
            console.print(f"[dim]Showing {best.player_name} (also matched: {others})[/]")
            return best
        for i, p in matches.iterrows():
            console.print(f"  [bold]{i + 1:>2}[/]. {p.player_name} "
                          f"[{POS_COLOR.get(p.position, 'white')}]{p.position}[/] {p.team}")
        try:
            pick = console.input("Pick a number (Enter to cancel): ").strip()
        except EOFError:
            return None
        if pick.isdigit() and 1 <= int(pick) <= len(matches):
            return matches.iloc[int(pick) - 1]
        return None

    def name_index(self) -> list[tuple[str, list[str], str]]:
        """(name, normalized name words, menu text) for autocomplete, best players first."""
        if self.week not in self._names:
            everyone = db.read_sql(self.conn, "SELECT player_id, player_name, position, team, week "
                                              "FROM player_games WHERE season = ?", [self.season])
            everyone = everyone.sort_values("week").groupby("player_id").last().reset_index()
            proj = self.wk.set_index("player_id")["projection"]
            everyone["proj"] = everyone["player_id"].map(proj)
            everyone = everyone.sort_values("proj", ascending=False, na_position="last")
            self._names[self.week] = [
                (r.player_name, [players._norm(w) for w in re.split(r"[\s-]+", r.player_name)],
                 f"{r.position} {r.team}" + (f"  {r.proj:.1f}" if pd.notna(r.proj) else "  no game"))
                for r in everyone.itertuples()]
        return self._names[self.week]

    def row(self, player_id: str) -> pd.Series | None:
        r = self.wk[self.wk["player_id"] == player_id]
        return None if r.empty else r.iloc[0]

    def no_game_reason(self, p: pd.Series) -> str:
        return (players.unavailable_reason(self.conn, p.player_id, self.season, self.week)
                or "no game this week (bye?)")

    # ---------- views ----------
    def card(self, p: pd.Series) -> None:
        r = self.row(p.player_id)
        log = players.game_log(self.conn, p.player_id, self.season)
        color = POS_COLOR.get(p.position, "white")
        title = f"[bold]{p.player_name}[/]  [{color}]{p.position}[/] {p.team}"

        if r is None:
            head = Text(f"Week {self.week}: {self.no_game_reason(p)}", style="yellow")
            body = [head]
        else:
            n_pos = int((self.wk["position"] == r.position).sum())
            title += (f"  ·  {r.position}{int(r.role_rank)}  ·  "
                      f"{'vs' if r.home else '@'} {r.opp}")
            scale = max(40.0, float(r.ceiling) + 2) if pd.notna(r.ceiling) else 40.0
            proj_line = Text.assemble(
                (f"Week {self.week}  ", "bold"),
                (f"{r.projection:.1f} pts", f"bold {color}"),
                f"   rank {r.position}{int(r.pos_rank)} of {n_pos}")
            if self.played and pd.notna(r.get("actual")):
                diff = r.actual - r.projection
                proj_line.append(f"   actual {r.actual:.1f} ({diff:+.1f})",
                                 style="green" if diff >= 0 else "red")
            body = [proj_line]
            if pd.notna(r.floor):
                rng = Text(f"floor {r.floor:>4.1f} ", style="red3")
                rng.append_text(range_bar(r.floor, r.projection, r.ceiling, scale))
                rng.append(f" {r.ceiling:.1f} ceiling", style="green3")
                body.append(rng)
            flags = status_flags(r)
            if r.get("note"):
                flags = ", ".join(x for x in [flags, f"your note: {r.note} "
                                              f"(model {r.model_projection:.1f})"] if x)
            if flags:
                body.append(Text(flags, style="yellow"))
        console.print(Panel(Group(*body), title=title, title_align="left",
                            border_style=color, box=box.ROUNDED))

        if r is not None:
            qb_names = dict(zip(self.wk["player_id"], self.wk["player_name"]))
            lines = matchup_lines(r, self.wk, qb_names)
            console.print(Panel("\n".join(f"• {line}" for line in lines), title="Matchup",
                                title_align="left", border_style="dim", box=box.ROUNDED))

        if not log.empty:
            recent = log.tail(8)
            console.print(f"[bold]Season[/] {log.points.mean():.1f} pts/g over {len(log)} games"
                          f" · last 3 {log.points.tail(3).mean():.1f}"
                          f" · high {log.points.max():.1f}"
                          f"   [bright_blue]{spark(log.points.tolist())}[/]")
            t = Table(box=box.SIMPLE_HEAD)
            t.add_column("Wk", justify="right")
            t.add_column("Opp")
            t.add_column("Pts", justify="right", style="bold")
            cols = LOG_COLUMNS.get(p.position, LOG_COLUMNS["WR"])
            for _, header in cols:
                t.add_column(header, justify="right")
            for _, g in recent.iterrows():
                vals = []
                for col, _ in cols:
                    v = g[col]
                    vals.append("-" if pd.isna(v) else
                                f"{v * 100:.0f}" if col in PCT_COLUMNS else f"{v:.0f}")
                t.add_row(str(g.week), str(g.opp), f"{g.points:.1f}", *vals)
            console.print(t)
            missed = players.missed_weeks(self.conn, log, self.season)
            if missed:
                console.print(f"[dim]Missed: {missed_summary(missed)}[/]")

    def compare(self, queries: list[str]) -> None:
        found = [p for p in (self.find(q) for q in queries) if p is not None]
        if len(found) < 2:
            return
        rows = [(p, self.row(p.player_id)) for p in found]
        best = max((r.projection for _, r in rows if r is not None), default=None)
        t = Table(box=box.ROUNDED, title=f"Week {self.week} comparison", title_justify="left")
        t.add_column("")
        for p, _ in rows:
            t.add_column(f"[bold]{p.player_name}[/]", justify="right")

        def add(label, fn):
            t.add_row(label, *[fn(p, r) for p, r in rows])

        add("Team / role", lambda p, r: f"{p.team} " + (f"{r.position}{int(r.role_rank)}"
                                                          if r is not None else p.position))
        add("Opponent", lambda p, r: "-" if r is None else f"{'vs' if r.home else '@'} {r.opp}")
        add("Projection", lambda p, r: "[yellow]out / bye[/]" if r is None else
            (f"[bold green]{r.projection:.1f}[/]" if r.projection == best
             else f"{r.projection:.1f}"))
        add("Floor - ceiling", lambda p, r: "-" if r is None else
            f"{fmt(r.floor)} - {fmt(r.ceiling)}")
        add("Position rank", lambda p, r: "-" if r is None else f"{r.position}{int(r.pos_rank)}")
        if self.played:
            add("Actual", lambda p, r: "-" if r is None else fmt(r.get("actual")))
        logs = {p.player_id: players.game_log(self.conn, p.player_id, self.season)
                for p, _ in rows}
        add("Season pts/g", lambda p, r: fmt(logs[p.player_id].points.mean()))
        add("Last 3 pts/g", lambda p, r: fmt(logs[p.player_id].points.tail(3).mean()))
        add("Trend", lambda p, r: spark(logs[p.player_id].points.tail(8).tolist()))
        add("Usage worth (xFP, last 3)", lambda p, r: "-" if r is None else fmt(r.get("xfp_l3")))
        add("Flags", lambda p, r: self.no_game_reason(p) if r is None else
            (status_flags(r) or "-"))
        console.print(t)

    def top(self, pos: str | None, n: int) -> None:
        df = self.wk if pos is None else self.wk[self.wk["position"] == pos]
        df = df.sort_values("projection", ascending=False).head(n)
        t = Table(box=box.SIMPLE_HEAD, title_justify="left",
                  title=f"Week {self.week} top {n} {pos or 'players'}")
        for c, j in [("#", "right"), ("Player", "left"), ("Team", "left"), ("Role", "left"),
                     ("Opp", "left"), ("Floor", "right"), ("Proj", "right"),
                     ("Ceiling", "right")]:
            t.add_column(c, justify=j)
        if self.played:
            t.add_column("Actual", justify="right")
        t.add_column("Flags", style="yellow", max_width=36, overflow="ellipsis", no_wrap=True)
        for i, (_, r) in enumerate(df.iterrows(), 1):
            color = POS_COLOR.get(r.position, "white")
            cells = [str(i), r.player_name, r.team, f"[{color}]{r.position}{int(r.role_rank)}[/]",
                     r.opp, fmt(r.floor), f"[bold]{r.projection:.1f}[/]", fmt(r.ceiling)]
            if self.played:
                cells.append(fmt(r.get("actual")))
            cells.append(status_flags(r))
            t.add_row(*cells)
        console.print(t)

    def lineup(self, path=ROOT / "lineup.yaml") -> None:
        with open(path) as f:
            cfg = yaml.safe_load(f) or {}
        slots = ([(n, "starter") for n in cfg.get("starters") or []]
                 + [(n, "bench") for n in cfg.get("bench") or []])
        out = []
        for name, slot in slots:
            m = players.search(self.conn, name, self.season)
            if m.empty:
                out.append({"slot": slot, "player": name, "pos": "?", "proj": 0.0,
                            "flags": "not found"})
                continue
            p = m.iloc[0]
            r = self.row(p.player_id)
            item = {"slot": slot, "player": p.player_name, "pos": p.position, "team": p.team}
            if r is None:
                item.update(proj=0.0, flags=self.no_game_reason(p))
            else:
                item.update(role=f"{r.position}{int(r.role_rank)}", opp=r.opp, floor=r.floor,
                            proj=r.projection, ceiling=r.ceiling, actual=r.get("actual"),
                            flags=", ".join(x for x in [status_flags(r),
                                                        r.get("note") and "note"] if x))
            out.append(item)
        t_all = pd.DataFrame(out)
        for slot, title in [("starter", "Starters"), ("bench", "Bench")]:
            s = t_all[t_all["slot"] == slot]
            if s.empty:
                continue
            t = Table(box=box.SIMPLE_HEAD, title_justify="left",
                      title=f"{title}, week {self.week}: {s['proj'].sum():.1f} projected" +
                      (f" · {pd.to_numeric(s.get('actual'), errors='coerce').sum():.1f} actual"
                       if self.played and "actual" in s else ""))
            for c, j in [("Player", "left"), ("Role", "left"), ("Opp", "left"),
                         ("Floor", "right"), ("Proj", "right"), ("Ceiling", "right")]:
                t.add_column(c, justify=j)
            if self.played:
                t.add_column("Actual", justify="right")
            t.add_column("Range", no_wrap=True)
            t.add_column("Flags", style="yellow", max_width=34, overflow="ellipsis", no_wrap=True)
            for _, x in s.iterrows():
                color = POS_COLOR.get(x["pos"], "white")
                has = pd.notna(x.get("floor"))
                role = x.get("role") if pd.notna(x.get("role")) else x["pos"]
                opp = x.get("opp") if pd.notna(x.get("opp")) else "-"
                cells = [x["player"], f"[{color}]{role}[/]", opp, fmt(x.get("floor")),
                         f"[bold]{x['proj']:.1f}[/]", fmt(x.get("ceiling"))]
                if self.played:
                    cells.append(fmt(x.get("actual")))
                cells.append(range_bar(x["floor"], x["proj"], x["ceiling"], 40, 20) if has else "")
                cells.append(x.get("flags") or "")
                t.add_row(*cells)
            console.print(t)
        # swaps: QB with QB; RB/WR/TE can swap through the flex
        grp = lambda pos: "QB" if pos == "QB" else "FLEX"  # noqa: E731
        st = t_all[(t_all["slot"] == "starter") & (t_all["pos"] != "?")]
        bn = t_all[(t_all["slot"] == "bench") & (t_all["pos"] != "?")]
        swaps = []
        for _, b in bn.iterrows():
            pool = st[st["pos"].map(grp) == grp(b["pos"])].sort_values("proj")
            if not pool.empty and b["proj"] > pool.iloc[0]["proj"]:
                w = pool.iloc[0]
                swaps.append((b["proj"] - w["proj"],
                              f"  Start [bold]{b['player']}[/] ({b['proj']:.1f}) over "
                              f"{w['player']} ({w['proj']:.1f}): "
                              f"[green]+{b['proj'] - w['proj']:.1f}[/]"))
        swaps = [s for _, s in sorted(swaps, reverse=True)]
        if swaps:
            console.print("[bold]Possible swaps[/] (RB/WR/TE compared through the flex):")
            console.print("\n".join(swaps))
        else:
            console.print("[dim]No bench player is projected above a starter.[/]")

    def help(self) -> None:
        console.print(Panel(
            "[bold]<name>[/]              player card (e.g. [cyan]bowers[/], [cyan]jamarr[/])\n"
            "[bold]<name> vs <name>[/]    compare players (or [cyan]compare a, b, c[/])\n"
            "[bold]top [pos] [n][/]       rankings (e.g. [cyan]top wr 15[/], [cyan]top 30[/])\n"
            "[bold]lineup[/]              your lineup.yaml with swaps\n"
            "[bold]week <n>[/]            switch weeks (played weeks show actual points)\n"
            "[bold]q[/]                   quit",
            title="Commands", title_align="left", border_style="dim", box=box.ROUNDED))

    # ---------- command loop ----------
    def run(self, cmd: str) -> bool:
        """Handle one command; False means quit."""
        cmd = cmd.strip()
        low = cmd.lower()
        if not cmd:
            return True
        if low in {"q", "quit", "exit"}:
            return False
        if low in {"help", "?", "h"}:
            self.help()
        elif m := re.fullmatch(r"week\s+(\d+)", low):
            self.set_week(int(m.group(1)))
            state = "played: showing actual points" if self.played else "upcoming"
            console.print(f"[bold]Week {self.week}[/] ({state})")
        elif m := re.fullmatch(r"top(?:\s+(qb|rb|wr|te))?(?:\s+(\d+))?", low):
            self.top(m.group(1).upper() if m.group(1) else None, int(m.group(2) or 12))
        elif low == "lineup":
            self.lineup()
        elif low.startswith("compare "):
            self.compare([q for q in re.split(r",|\s+vs\.?\s+", cmd[8:]) if q.strip()])
        elif re.search(r"\s+vs\.?\s+", low):
            self.compare([q for q in re.split(r"\s+vs\.?\s+", cmd, flags=re.I) if q.strip()])
        else:
            p = self.find(cmd)
            if p is not None:
                self.card(p)
        return True

    def loop(self) -> None:
        state = "played" if self.played else "upcoming"
        console.print(Panel(f"[bold]NFL Fantasy Projector[/]  ·  {self.season} week {self.week} "
                            f"({state})\nStart typing a name: suggestions appear as you type (arrows/Tab to pick). [cyan]help[/] for commands, "
                            f"[cyan]q[/] to quit.", border_style="bright_blue", box=box.ROUNDED))
        session = (PromptSession(completer=NameCompleter(self), complete_while_typing=True)
                   if sys.stdin.isatty() else None)
        while True:
            try:
                if session:  # live suggestions: arrow keys / Tab to pick, Enter to run
                    console.print()
                    cmd = session.prompt(HTML(f"<b><ansibrightblue>wk{self.week} ›</ansibrightblue></b> "))
                else:
                    cmd = console.input(f"\n[bold bright_blue]wk{self.week} ›[/] ")
            except (EOFError, KeyboardInterrupt):
                console.print()
                break
            if not self.run(cmd):
                break


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__,
                                     formatter_class=argparse.RawDescriptionHelpFormatter)
    parser.add_argument("commands", nargs="*", help="commands to run, then exit")
    parser.add_argument("--week", type=int, help="default: next unplayed week")
    parser.add_argument("--season", type=int, default=SEASON)
    args = parser.parse_args()
    dash = Dashboard(args.season, args.week)
    try:
        if args.commands:
            dash.interactive = False
            for c in args.commands:
                console.rule(f"[dim]{c}[/]", style="dim")
                dash.run(c)
        else:
            dash.loop()
    finally:
        dash.conn.close()


if __name__ == "__main__":
    main()
