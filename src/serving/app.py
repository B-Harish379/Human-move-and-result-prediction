"""Streamlit demo UI: chessboard, FEN/PGN loading, step through moves, Elo inputs,
Rating-Aware toggle, Win/Draw/Loss bar, candidate moves table, Stockfish lines.

Run from the chess2 folder:   streamlit run src/serving/app.py
"""
import base64
import io
import json
import os
import sys
from pathlib import Path

ROOT = Path(__file__).resolve().parents[2]
SAVED_POSITIONS_PATH = ROOT / "data" / "saved_positions.json"
sys.path.insert(0, str(ROOT))
os.chdir(ROOT)

import chess
import chess.pgn
import chess.svg
import streamlit as st

from src.serving.predictor import Predictor, board_from_text

st.set_page_config(page_title="Chess move analysis", layout="wide", initial_sidebar_state="collapsed")

PIECE_IMAGES = {
    symbol: "data:image/svg+xml;base64," + base64.b64encode(
        chess.svg.piece(chess.Piece.from_symbol(symbol)).encode("utf-8")
    ).decode("ascii")
    for symbol in "KQRBNPkqrbnp"
}

BOARD_HTML = """
<div class="board-wrap">
  <div class="board" aria-label="Interactive chess board"></div>
  <div class="promotion" aria-label="Choose promotion" hidden></div>
  <div class="board-hint">Click a piece, then its destination · or drag it</div>
</div>
"""
BOARD_CSS = """
.board-wrap { position:relative; width:min(100%, 600px); margin:0 auto; user-select:none; }
.board { display:grid; grid-template-columns:repeat(8,1fr); aspect-ratio:1; overflow:hidden; border:8px solid #343b43; border-radius:8px; box-shadow:0 16px 40px #15202b24, 0 2px 6px #15202b30; touch-action:none; }
.square { position:relative; display:grid; place-items:center; aspect-ratio:1; cursor:pointer; }
.square { transition:filter .18s ease, box-shadow .18s ease; }
.square.light { background:#eee9dd; } .square.dark { background:#75975c; }
.square.last::before { content:""; position:absolute; inset:0; background:#f2dc5a66; }
.square.selected { box-shadow:inset 0 0 0 4px #f1c84b; z-index:1; }
.piece { position:relative; z-index:2; display:block; width:96%; height:96%; object-fit:contain; filter:drop-shadow(0 2px 1px #18211955); cursor:grab; transition:transform .15s ease, filter .15s ease; }
.square:hover .piece { transform:scale(1.06); filter:drop-shadow(0 4px 3px #18211966); } .piece:active { cursor:grabbing; }
.dot { position:absolute; width:24%; aspect-ratio:1; border-radius:50%; background:#22301d70; z-index:3; pointer-events:none; animation:legalPulse 1.5s ease-in-out infinite; }
.capture { position:absolute; inset:4%; border:5px solid #22301d66; border-radius:50%; z-index:3; pointer-events:none; }
.coord { position:absolute; z-index:4; bottom:3px; left:4px; font:700 clamp(9px,1vw,12px)/1 sans-serif; opacity:.85; pointer-events:none; }
.light .coord { color:#75975c; } .dark .coord { color:#eee9dd; }
.board-hint { text-align:center; color:#74808a; font:13px sans-serif; padding:12px 0 2px; }
.promotion { position:absolute; z-index:5; right:8%; top:8%; display:flex; flex-direction:column; background:#fff; padding:5px; border-radius:10px; box-shadow:0 5px 25px #0005; }
.promotion button { border:0; background:#f3f0e9; width:48px; height:48px; font:34px "Segoe UI Symbol","Noto Sans Symbols 2",serif; cursor:pointer; border-radius:6px; }
.promotion button:hover { background:#e8d17d; } .promotion[hidden] { display:none; }
@keyframes legalPulse { 0%,100% { transform:scale(.82); opacity:.56 } 50% { transform:scale(1.08); opacity:.88 } }
@keyframes arrive { 0% { transform:scale(.76) translateY(-5px); opacity:.55 } 72% { transform:scale(1.07) translateY(1px) } 100% { transform:scale(1); opacity:1 } }
.piece.arrived { animation:arrive .34s cubic-bezier(.2,.8,.2,1); }
@media (prefers-reduced-motion:reduce) { *,*::before,*::after { animation-duration:.01ms!important; transition-duration:.01ms!important; } }
"""
BOARD_JS = r"""
export default function(component) {
  const root = component.parentElement;
  const board = root.querySelector('.board');
  const picker = root.querySelector('.promotion');
  let selected = null, dragged = null;
  function render() {
    const data = component.data || {};
    const fen = (data.fen || '').split(' ')[0].split('/');
    const pieces = {};
    fen.forEach((row, r) => { let c=0; for (const ch of row) { if (/\d/.test(ch)) c += Number(ch); else { pieces[String.fromCharCode(97+c)+(8-r)] = ch; c++; } } });
    const legal = data.legal || [];
    const targets = selected ? legal.filter(m => m.slice(0,2)===selected).map(m=>m.slice(2,4)) : [];
    board.innerHTML = '';
    for (let r=0;r<8;r++) for (let c=0;c<8;c++) {
      const sq=String.fromCharCode(97+c)+(8-r), el=document.createElement('div');
      el.className='square '+((r+c)%2?'dark':'light'); el.dataset.square=sq;
      if ((data.last||'').slice(0,2)===sq || (data.last||'').slice(2,4)===sq) el.classList.add('last');
      if (selected===sq) el.classList.add('selected');
      if (targets.includes(sq)) { const mark=document.createElement('i'); mark.className=pieces[sq]?'capture':'dot'; el.appendChild(mark); }
      if (pieces[sq]) { const p=document.createElement('img'); p.className='piece'; p.alt=pieces[sq]; p.draggable=false; p.src=data.pieces[pieces[sq]]; if (sq===data.arrived) p.classList.add('arrived'); el.appendChild(p); }
      if (c===0) { const co=document.createElement('span'); co.className='coord'; co.textContent=String(8-r); el.appendChild(co); }
      if (r===7) { const co=document.createElement('span'); co.className='coord'; co.style='left:auto;right:4px'; co.textContent=String.fromCharCode(97+c); el.appendChild(co); }
      el.addEventListener('click',()=>clickSquare(sq));
      el.addEventListener('pointerdown',e=>{ if(pieces[sq] && legal.some(m=>m.slice(0,2)===sq)){ dragged=sq; el.setPointerCapture(e.pointerId); } });
      el.addEventListener('pointerup',e=>{ if(!dragged) return; const from=dragged; dragged=null; const at=document.elementFromPoint(e.clientX,e.clientY)?.closest('[data-square]')?.dataset.square; if(at && at!==from && legal.some(m=>m.slice(0,2)===from && m.slice(2,4)===at)) commit(legal.filter(m=>m.slice(0,2)===from && m.slice(2,4)===at)); });
      board.appendChild(el);
    }
  }
  function animateMove(uci) {
    const from=uci.slice(0,2), to=uci.slice(2,4);
    const fromEl=board.querySelector(`[data-square="${from}"]`);
    const toEl=board.querySelector(`[data-square="${to}"]`);
    const piece=fromEl?.querySelector('.piece');
    if(!fromEl || !toEl || !piece) return;
    const symbol=piece.alt, ff=from.charCodeAt(0)-97, tf=to.charCodeAt(0)-97;
    if(symbol.toLowerCase()==='p' && ff!==tf && !toEl.querySelector('.piece'))
      board.querySelector(`[data-square="${to[0]}${from[1]}"]`)?.querySelector('.piece')?.remove();
    if(symbol.toLowerCase()==='k' && Math.abs(tf-ff)===2) {
      const step=tf>ff?1:-1;
      const rookFrom=String.fromCharCode(step>0?104:97)+from[1];
      const rookTo=String.fromCharCode(ff+step)+from[1];
      const rook=board.querySelector(`[data-square="${rookFrom}"]`)?.querySelector('.piece');
      const rookTarget=board.querySelector(`[data-square="${rookTo}"]`);
      if(rook && rookTarget) rookTarget.appendChild(rook);
    }
    toEl.querySelector('.piece')?.remove();
    piece.remove();
    if(uci.length===5) {
      const promoted=uci[4], color=symbol===symbol.toUpperCase();
      const shown=color?promoted.toUpperCase():promoted;
      piece.alt=shown; piece.src=component.data.pieces[shown];
    }
    board.querySelectorAll('.last,.selected,.dot,.capture').forEach(el=>{
      if(el.classList.contains('dot') || el.classList.contains('capture')) { el.remove(); return; }
      el.classList.remove('last','selected');
    });
    fromEl.classList.add('last'); toEl.classList.add('last');
    toEl.appendChild(piece);
    piece.classList.remove('arrived'); void piece.offsetWidth; piece.classList.add('arrived');
    setTimeout(()=>piece.classList.remove('arrived'),380);
    selected=null;
  }
  function clickSquare(sq) {
    const legal=component.data?.legal||[];
    if(selected && legal.some(m=>m.slice(0,2)===selected && m.slice(2,4)===sq)) { commit(legal.filter(m=>m.slice(0,2)===selected && m.slice(2,4)===sq)); return; }
    if(legal.some(m=>m.slice(0,2)===sq)) selected=sq; else selected=null;
    render();
  }
  function commit(candidates) {
    selected=null;
    if(candidates.length>1 && candidates[0].length===5) { showPromotion(candidates); return; }
    picker.hidden=true; animateMove(candidates[0]); component.setTriggerValue('move', candidates[0]);
  }
  function showPromotion(candidates) {
    picker.innerHTML=''; picker.hidden=false;
    const white=(component.data.fen||'').split(' ')[1]==='w';
    for(const t of ['q','r','b','n']) { const m=candidates.find(x=>x.endsWith(t)); if(!m) continue; const b=document.createElement('button'), symbol=white?t.toUpperCase():t; const image=document.createElement('img'); image.src=component.data.pieces[symbol]; image.alt=({q:'Queen',r:'Rook',b:'Bishop',n:'Knight'})[t]; image.style='width:100%;height:100%;object-fit:contain'; b.title=image.alt; b.replaceChildren(image); b.onclick=()=>{picker.hidden=true; animateMove(m); component.setTriggerValue('move',m);}; picker.appendChild(b); }
  }
  render();
  component.onDataChange = render;
}
"""
chess_board = st.components.v2.component("interactive_chess_board", html=BOARD_HTML, css=BOARD_CSS, js=BOARD_JS)

MOVE_CARDS_HTML = '<div class="candidate-grid" aria-label="Suggested human moves"></div>'
MOVE_CARDS_CSS = """
.candidate-grid { display:grid; grid-template-columns:repeat(2,minmax(0,1fr)); gap:12px; }
.candidate-card { min-width:0; padding:9px 10px 7px; border:1px solid #d9b85b33; border-radius:12px; animation:moveCardIn .2s ease-out both; transition:transform .18s ease,border-color .18s ease; }
.candidate-card:hover { transform:translateY(-2px) scale(1.015); border-color:#d9b85b; }
.candidate-card button { width:100%; min-height:42px; padding:8px 10px; color:inherit; background:#ffffff08; border:1px solid #ffffff24; border-radius:9px; font:600 14px sans-serif; cursor:pointer; transition:background .16s ease,transform .16s ease; }
.candidate-card:hover button { background:#d9b85b20; }
.candidate-card button:active { transform:scale(.98); }
.candidate-card .eval { padding:8px 1px 0; color:#aab2bd; font:12px sans-serif; }
@keyframes moveCardIn { from { opacity:0; transform:translateY(4px); } to { opacity:1; transform:translateY(0); } }
@media(prefers-reduced-motion:reduce) { .candidate-card { animation:none; } }
"""
MOVE_CARDS_JS = r"""
export default function(component) {
  const grid=component.parentElement.querySelector('.candidate-grid');
  grid.innerHTML='';
  for(const candidate of component.data?.candidates||[]) {
    const card=document.createElement('div'); card.className='candidate-card';
    const button=document.createElement('button'); button.type='button';
    button.textContent=`${candidate.san}  ·  ${candidate.play_pct.toFixed(0)}%`;
    const detail=document.createElement('div'); detail.className='eval'; detail.textContent=`Eval ${candidate.eval}`;
    card.append(button,detail);
    button.addEventListener('click',()=>component.setTriggerValue('move',candidate.uci));
    grid.appendChild(card);
  }
}
"""
move_cards = st.components.v2.component("chess_move_preview_cards", html=MOVE_CARDS_HTML,
                                        css=MOVE_CARDS_CSS, js=MOVE_CARDS_JS)


@st.cache_resource(show_spinner="Loading Stockfish, Maia2 and the trained models (first time only)...")
def get_predictor():
    return Predictor()


@st.cache_data(show_spinner=False, max_entries=128)
def run_analysis(start_fen, moves, ply, white_elo, black_elo, aware):
    board = chess.Board(start_fen)
    for u in moves[:ply]:
        board.push_uci(u)
    return get_predictor().analyze(board, white_elo, black_elo, aware)


def show_analysis(res):
    """Render one completed analysis pass; no timed fragment remounts the cards."""
    st.subheader("Position outlook")
    w = res["wdl"]
    wdl_bar(w["white"], w["draw"], w["black"])
    if res["terminal"]:
        st.info("The game is over in this position.")
        return
    if res.get("forced_move"):
        st.caption("Only one legal move, so these are the odds after that forced move.")

    st.subheader("Suggested moves")
    st.caption("Choose a move here or play it directly on the board.")
    cards_result = move_cards(
        data={"candidates": [{**candidate, "eval": fmt_eval(candidate["eval_white"])}
                             for candidate in res["candidates"][:8]]},
        on_move_change=lambda: None,
        key="suggested_move_cards",
    )
    selected_move = getattr(cards_result, "move", None)
    if selected_move:
        play(selected_move)
        st.rerun()

    if res["engine_lines"]:
        with st.expander(f"Engine lines · depth {res['engine_lines'][0]['depth']}"):
            eval_bar(res["engine_lines"][0]["eval_white"])
            for i, line in enumerate(res["engine_lines"], 1):
                st.markdown(f"{i}. **{line['san']}** `{fmt_eval(line['eval_white'])}`  {line['pv']}")


# ------------------------------------------------------------------ state and callbacks
def init_state():
    ss = st.session_state
    ss.setdefault("start_fen", chess.STARTING_FEN)
    ss.setdefault("moves", [])
    ss.setdefault("ply", 0)
    ss.setdefault("msg", "")


def current_board():
    ss = st.session_state
    board = chess.Board(ss.start_fen)
    for u in ss.moves[: ss.ply]:
        board.push_uci(u)
    return board


def load_fen():
    try:
        board, _ = board_from_text(st.session_state.fen_text)
    except ValueError as e:
        st.session_state.msg = f"Could not load the FEN: {e}"
        return
    if board.move_stack or st.session_state.fen_text.split()[0].count("/") != 7:
        st.session_state.msg = "That looks like a PGN. Use the PGN box instead."
        return
    st.session_state.update(start_fen=board.fen(), moves=[], ply=0, msg="")


def load_pgn():
    up = st.session_state.get("pgn_file")
    text = up.getvalue().decode("utf-8", errors="replace") if up else st.session_state.get("pgn_text", "")
    game = chess.pgn.read_game(io.StringIO(text)) if text.strip() else None
    moves = [m.uci() for m in game.mainline_moves()] if game else []
    if not moves:
        st.session_state.msg = "Could not read any moves from that PGN."
        return
    st.session_state.update(start_fen=game.board().fen(), moves=moves, ply=len(moves), msg="")


def read_saved_positions():
    try:
        saved = json.loads(SAVED_POSITIONS_PATH.read_text(encoding="utf-8"))
        return saved if isinstance(saved, dict) else {}
    except (OSError, json.JSONDecodeError):
        return {}


def write_saved_positions(saved):
    SAVED_POSITIONS_PATH.parent.mkdir(parents=True, exist_ok=True)
    temporary = SAVED_POSITIONS_PATH.with_suffix(".tmp")
    temporary.write_text(json.dumps(saved, indent=2), encoding="utf-8")
    temporary.replace(SAVED_POSITIONS_PATH)


def save_current_position():
    ss = st.session_state
    name = ss.get("save_position_name", "").strip()
    if not name:
        ss.msg = "Enter a name before saving this game or position."
        return
    saved = read_saved_positions()
    saved[name] = {"start_fen": ss.start_fen, "moves": list(ss.moves[:ss.ply])}
    write_saved_positions(saved)
    ss.saved_position_choice = name
    ss.msg = f"Saved “{name}”."


def load_saved_position():
    ss = st.session_state
    name = ss.get("saved_position_choice", "")
    saved = read_saved_positions()
    entry = saved.get(name)
    if not entry:
        ss.msg = "Choose a saved game or position first."
        return
    try:
        start_fen = entry["start_fen"]
        moves = list(entry.get("moves", []))
        replay = chess.Board(start_fen)
        for uci in moves:
            replay.push_uci(uci)
    except (KeyError, TypeError, ValueError) as exc:
        ss.msg = f"Could not load that saved position: {exc}"
        return
    ss.update(start_fen=start_fen, moves=moves, ply=len(moves), fen_text=start_fen, msg="")


def delete_saved_position():
    ss = st.session_state
    name = ss.get("saved_position_choice", "")
    saved = read_saved_positions()
    if name in saved:
        del saved[name]
        write_saved_positions(saved)
        ss.saved_position_choice = ""
        ss.msg = f"Deleted “{name}”."


def read_featured_positions():
    try:
        items = json.loads((ROOT / "data" / "featured_positions.json").read_text(encoding="utf-8"))
        return items if isinstance(items, list) else []
    except (OSError, json.JSONDecodeError):
        return []


def load_featured_position():
    ss = st.session_state
    name = ss.get("featured_position_choice", "")
    entry = next((item for item in read_featured_positions() if item.get("name") == name), None)
    if not entry:
        ss.msg = "Choose one of the quick prediction examples first."
        return
    try:
        board = chess.Board(entry["fen"])
        start_fen = board.fen()
    except (KeyError, ValueError) as exc:
        ss.msg = f"Could not load that quick position: {exc}"
        return
    ss.update(start_fen=start_fen, moves=[], ply=0, fen_text=start_fen,
              white_elo=int(entry["white_elo"]), black_elo=int(entry["black_elo"]),
              rating_aware=True, _quick_position=entry, msg="")


def request_full_analysis():
    st.session_state["_force_analysis"] = True


def step(delta=None, to=None):
    ss = st.session_state
    new = to if to is not None else ss.ply + delta
    ss.ply = max(0, min(new, len(ss.moves)))


def play(uci):
    ss = st.session_state
    ss.moves = ss.moves[: ss.ply] + [uci]          # playing from an earlier point starts a new line
    ss.ply = len(ss.moves)
    ss.msg = ""


# ------------------------------------------------------------------ display helpers
def wdl_bar(w, d, b):
    seg = lambda frac, bg, fg, label: (
        f'<div style="width:{max(frac, 0.0) * 100:.1f}%;background:{bg};color:{fg};display:flex;'
        f'align-items:center;justify-content:center;overflow:hidden">{label}</div>')
    st.markdown(
        '<div style="display:flex;height:36px;border-radius:6px;overflow:hidden;border:1px solid #888;'
        'font:600 14px sans-serif">'
        + seg(w, "#f2f2f2", "#222", f"{w:.0%}") + seg(d, "#9aa0a6", "#fff", f"{d:.0%}" if d >= 0.06 else "")
        + seg(b, "#2b2b2b", "#fff", f"{b:.0%}") + "</div>"
        '<div style="display:flex;justify-content:space-between;font:12px sans-serif;color:#888;margin-top:2px">'
        f"<span>White wins</span><span>Draw {d:.1%}</span><span>Black wins</span></div>", unsafe_allow_html=True)


def eval_bar(ev):
    if isinstance(ev, str):
        white = 1.0 if ev.startswith("+") else 0.0
        label = ev
    else:
        white = 1 / (1 + 10 ** (-ev * 100 / 400))
        label = f"{ev:+.2f}"
    st.markdown(
        '<div style="display:flex;height:22px;border-radius:5px;overflow:hidden;border:1px solid #888;font:600 12px sans-serif">'
        f'<div style="width:{white * 100:.1f}%;background:#f2f2f2;color:#222;padding-left:6px;display:flex;align-items:center">{label}</div>'
        '<div style="flex:1;background:#2b2b2b"></div></div>', unsafe_allow_html=True)


def fmt_eval(v):
    return v if isinstance(v, str) else f"{v:+.2f}"


# ------------------------------------------------------------------ page
init_state()
ss = st.session_state

with st.sidebar:
    st.header("Settings")
    aware = st.toggle("Rating Aware", value=False,
                      key="rating_aware",
                      help="Off: equal strong-human baseline. On: use the Elo ratings below.")
    white_elo = st.number_input("White Elo", 1000, 3000, 1800, 50, key="white_elo", disabled=not aware)
    black_elo = st.number_input("Black Elo", 1000, 3000, 1800, 50, key="black_elo", disabled=not aware)
    st.divider()
    st.subheader("Quick W/D/L examples")
    st.caption("Five held-out FIDE game positions with cached forecasts for instant results.")
    featured_positions = read_featured_positions()
    featured_names = [""] + [item["name"] for item in featured_positions]
    st.selectbox("Choose a position", featured_names, key="featured_position_choice",
                 format_func=lambda name: "Select a quick example…" if not name else name)
    st.button("Show instant prediction", on_click=load_featured_position,
              disabled=not st.session_state.get("featured_position_choice"), use_container_width=True)
    st.divider()
    st.subheader("Load a position")
    st.text_input("FEN", value=chess.STARTING_FEN, key="fen_text")
    st.button("Load FEN", on_click=load_fen)
    st.subheader("Load a game")
    st.file_uploader("Upload a PGN", type=["pgn", "txt"], key="pgn_file")
    st.text_area("...or paste a PGN", key="pgn_text", height=110)
    st.button("Load PGN", on_click=load_pgn)
    st.divider()
    st.subheader("Saved games & positions")
    st.caption("Save the current board and move line, then load it later to continue analysis.")
    st.text_input("Save current as", key="save_position_name", placeholder="e.g. Sicilian middlegame")
    st.button("Save current game / position", on_click=save_current_position, use_container_width=True)
    saved_positions = read_saved_positions()
    saved_names = [""] + sorted(saved_positions, key=str.casefold)
    st.selectbox("Quick load", saved_names, key="saved_position_choice",
                 format_func=lambda name: "Choose a saved game or position…" if not name else name)
    saved_cols = st.columns(2)
    saved_cols[0].button("Load", on_click=load_saved_position,
                         disabled=not st.session_state.get("saved_position_choice"),
                         use_container_width=True)
    saved_cols[1].button("Delete", on_click=delete_saved_position,
                         disabled=not st.session_state.get("saved_position_choice"),
                         use_container_width=True)

st.title("Chess move analysis")
st.markdown("""<style>
  .block-container { padding-top:1.6rem; }
  .analysis-loading { min-height:104px; display:flex; align-items:center; gap:12px; color:#aab2bd; font-size:14px; }
  .loading-dot { width:10px; height:10px; flex:0 0 10px; border-radius:50%; background:#d9b85b; box-shadow:0 0 0 0 #d9b85b77; animation:thinkingPulse 1.4s ease-out infinite; }
  @keyframes thinkingPulse { 0% { box-shadow:0 0 0 0 #d9b85b77; transform:scale(.9); } 70% { box-shadow:0 0 0 9px #d9b85b00; transform:scale(1.08); } 100% { box-shadow:0 0 0 0 #d9b85b00; transform:scale(.9); } }
  div.stButton > button { border-radius:9px; transition:transform .15s ease, box-shadow .15s ease; }
  div.stButton > button:hover { transform:translateY(-1px); box-shadow:0 4px 12px #0002; }
  @media (prefers-reduced-motion: reduce) { .loading-dot { animation:none; } }
</style>""", unsafe_allow_html=True)
if ss.msg:
    st.warning(ss.msg)

board = current_board()
left, right = st.columns([6, 5], gap="large")

with left:
    last = chess.Move.from_uci(ss.moves[ss.ply - 1]) if ss.ply > 0 else None
    legal_uci = [m.uci() for m in board.legal_moves]
    board_result = chess_board(
        data={"fen": board.fen(), "legal": legal_uci, "last": last.uci() if last else "",
              "arrived": chess.square_name(last.to_square) if last else "", "pieces": PIECE_IMAGES},
        on_move_change=lambda: None,
        key="interactive_chess_board",
    )
    played = getattr(board_result, "move", None)
    if played:
        try:
            candidate = chess.Move.from_uci(played)
            if candidate in board.legal_moves:
                play(played)
                st.rerun()
        except ValueError:
            pass
    c = st.columns(4)
    c[0].button("⏮", on_click=step, kwargs={"to": 0}, disabled=ss.ply == 0)
    c[1].button("◀", on_click=step, kwargs={"delta": -1}, disabled=ss.ply == 0)
    c[2].button("▶", on_click=step, kwargs={"delta": 1}, disabled=ss.ply >= len(ss.moves))
    c[3].button("⏭", on_click=step, kwargs={"to": len(ss.moves)}, disabled=ss.ply >= len(ss.moves))
    st.markdown(f"**{'White' if board.turn else 'Black'} to move** · Move {board.fullmove_number}")
    if ss.moves:
        replay, parts = chess.Board(ss.start_fen), []
        for i, u in enumerate(ss.moves):
            m = chess.Move.from_uci(u)
            san = replay.san(m)
            label = f"{replay.fullmove_number}. {san}" if replay.turn else san
            parts.append(f"**{label}**" if i == ss.ply - 1 else label)
            replay.push(m)
        st.markdown(" ".join(parts))

analysis_key = (ss.start_fen, tuple(ss.moves[:ss.ply]), int(white_elo), int(black_elo), bool(aware))
quick = ss.get("_quick_position")
quick_matches = (quick and current_board().fen() == quick.get("fen") and
                 (not aware or (white_elo == quick.get("white_elo") and
                                black_elo == quick.get("black_elo"))))

if ss.get("_analysis_key") != analysis_key:
    ss["_analysis_key"] = analysis_key
    ss["_analysis_result"] = None
    ss["_analysis_error"] = ""
    ss["_force_analysis"] = False

should_analyze = not quick_matches or ss.get("_force_analysis", False)
if should_analyze and ss.get("_analysis_result") is None and not ss.get("_analysis_error"):
    try:
        with st.spinner("Analyzing this position…"):
            ss["_analysis_result"] = run_analysis(
                ss.start_fen, tuple(ss.moves), ss.ply,
                int(white_elo), int(black_elo), bool(aware))
    except Exception as exc:
        ss["_analysis_error"] = str(exc)
    ss["_force_analysis"] = False

with right:
    if ss.get("_analysis_result") is not None:
        show_analysis(ss["_analysis_result"])
    elif ss.get("_analysis_error"):
        st.error(f"Analysis failed: {ss['_analysis_error']}")
    elif quick_matches:
        forecast = quick["wdl_aware" if aware else "wdl_unaware"]
        st.subheader("Instant result forecast")
        wdl_bar(forecast["white"], forecast["draw"], forecast["black"])
        st.caption("Cached model forecast shown immediately for this example.")
        st.button("Run detailed engine analysis", on_click=request_full_analysis,
                  key="run_featured_analysis")
    else:
        st.info("Analysis will appear here after the position is evaluated.")
