import { Mic, RotateCcw, Send, Square } from 'lucide-react';
import { useEffect, useRef, useState, type FormEvent } from 'react';
import { Button, Spinner } from '../../components/ui/ui';
import { api, ApiError, type AssistantTurn } from '../../lib/api';
import { useLocale } from '../../lib/i18n';

type Msg = { id: number; from: 'me' | 'bot'; text: string; voice?: boolean };

// Keep the demo conversation when the owner navigates to another dashboard page and back.
const STORE = 'wasla.assistant.v1';
function loadStore(): { msgs: Msg[] } {
  try {
    const raw = sessionStorage.getItem(STORE);
    if (raw) {
      const d = JSON.parse(raw);
      if (Array.isArray(d.msgs)) return { msgs: d.msgs };
    }
  } catch { /* storage unavailable or corrupt */ }
  return { msgs: [] };
}
function saveStore(msgs: Msg[]) {
  try {
    if (msgs.length === 0) sessionStorage.removeItem(STORE);
    else sessionStorage.setItem(STORE, JSON.stringify({ msgs }));
  } catch { /* ignore */ }
}

export default function Assistant() {
  const { t } = useLocale();
  const initial = useRef(loadStore());
  const [msgs, setMsgs] = useState<Msg[]>(initial.current.msgs);
  const [text, setText] = useState('');
  const [busy, setBusy] = useState(false);
  const [rec, setRec] = useState(false);
  const [error, setError] = useState<string | null>(null);
  const msgsRef = useRef<Msg[]>(initial.current.msgs);
  const recorder = useRef<MediaRecorder | null>(null);
  const chunks = useRef<Blob[]>([]);
  const end = useRef<HTMLDivElement>(null);
  const seq = useRef(initial.current.msgs.reduce((n, m) => Math.max(n, m.id), 0));

  useEffect(() => { msgsRef.current = msgs; saveStore(msgs); }, [msgs]);
  useEffect(() => { end.current?.scrollIntoView({ behavior: 'smooth', block: 'end' }); }, [msgs, busy]);

  const push = (m: Omit<Msg, 'id'>) => setMsgs((x) => [...x, { ...m, id: ++seq.current }]);

  const history = (): AssistantTurn[] =>
    msgsRef.current.slice(-12).map((m) => ({ role: m.from === 'me' ? 'user' : 'assistant', text: m.text }));

  async function run(call: () => ReturnType<typeof api.assistant>, echoed: boolean) {
    setBusy(true);
    setError(null);
    try {
      const r = await call();
      if (!echoed && r.transcript) push({ from: 'me', text: r.transcript, voice: true });
      push({ from: 'bot', text: r.reply });
    } catch (e) {
      if (e instanceof ApiError && e.status === 422) setError(t('try.unclear'));
      else setError(e instanceof ApiError && e.status === 502 ? `${t('try.err502')}\n${e.code.slice(0, 240)}` : t('err.generic'));
    } finally {
      setBusy(false);
    }
  }

  async function send(e: FormEvent) {
    e.preventDefault();
    const v = text.trim();
    if (!v || busy) return;
    setText('');
    const past = history();
    push({ from: 'me', text: v });
    await run(() => api.assistant(v, past), true);
  }

  async function toggleMic() {
    if (rec) { recorder.current?.stop(); return; }
    try {
      const stream = await navigator.mediaDevices.getUserMedia({ audio: true });
      const mr = new MediaRecorder(stream);
      chunks.current = [];
      mr.ondataavailable = (ev) => { if (ev.data.size) chunks.current.push(ev.data); };
      mr.onstop = () => {
        stream.getTracks().forEach((tr) => tr.stop());
        setRec(false);
        const blob = new Blob(chunks.current, { type: mr.mimeType || 'audio/webm' });
        if (blob.size > 800) void run(() => api.assistantVoice(blob, history()), false);
      };
      recorder.current = mr;
      mr.start();
      setRec(true);
    } catch {
      setError(t('try.mic'));
    }
  }

  function reset() {
    setMsgs([]);
    setError(null);
  }

  const samples = [t('try.s1'), t('try.s2'), t('try.s3'), t('try.s4')];

  return (
    <div className="mx-auto flex h-[calc(100vh-176px)] min-h-[480px] max-w-3xl flex-col overflow-hidden rounded-[var(--radius-card)] border border-line bg-white shadow-card">
      <div className="flex items-center justify-between border-b border-line px-5 py-3.5">
        <p className="text-sm text-muted">{t('try.hint')}</p>
        <button onClick={reset} className="inline-flex items-center gap-1.5 rounded-lg px-2.5 py-1.5 text-sm font-medium text-body hover:bg-cream-2"><RotateCcw size={15} aria-hidden />{t('try.reset')}</button>
      </div>

      <div className="flex-1 space-y-3 overflow-y-auto bg-[#f4f0e8] px-4 py-5" aria-live="polite">
        {msgs.length === 0 && (
          <div className="mx-auto max-w-md pt-6 text-center">
            <p className="font-semibold text-ink">{t('try.empty')}</p>
            <div className="mt-4 flex flex-wrap justify-center gap-2">
              {samples.map((s) => (
                <button key={s} onClick={() => setText(s)} className="rounded-full border border-line-strong bg-white px-3.5 py-1.5 text-sm text-body transition-colors hover:border-espresso/30 hover:bg-cream cursor-pointer">{s}</button>
              ))}
            </div>
          </div>
        )}
        {msgs.map((m) => (
          <div key={m.id} className={`flex ${m.from === 'me' ? 'justify-start' : 'justify-end'}`}>
            <div className={`max-w-[82%] whitespace-pre-wrap rounded-2xl px-4 py-2.5 leading-7 shadow-xs ${m.from === 'me' ? 'rounded-ss-sm bg-espresso text-cream' : 'rounded-se-sm border border-line bg-white text-ink'}`}>
              {m.voice && <Mic size={14} className="me-1.5 inline text-brand-400" aria-hidden />}
              {m.text}
            </div>
          </div>
        ))}
        {busy && <div className="flex justify-end"><div className="rounded-2xl bg-white px-4 py-3 shadow-sm"><Spinner /></div></div>}
        <div ref={end} />
      </div>

      {error && <p role="alert" className="whitespace-pre-line border-t border-bad/20 bg-bad-bg px-5 py-2.5 text-sm text-bad">{error}</p>}
      <form onSubmit={send} className="flex items-center gap-2 border-t border-line p-3">
        <button type="button" onClick={toggleMic} disabled={busy} className={`grid size-12 shrink-0 place-items-center rounded-xl ${rec ? 'bg-bad text-white' : 'bg-cream-2 text-ink hover:bg-line'}`} aria-label={rec ? t('try.stop') : t('try.record')} aria-pressed={rec} style={rec ? { animation: 'pulse-ring 1.4s infinite' } : undefined}>
          {rec ? <Square size={18} /> : <Mic size={20} />}
        </button>
        <input value={text} onChange={(e) => setText(e.target.value)} placeholder={t('try.ph')} className="h-12 flex-1 rounded-xl border border-line-strong bg-white px-4 text-ink placeholder:text-muted/70 focus:border-brand-600" aria-label={t('try.ph')} />
        <Button type="submit" className="size-12 !px-0" disabled={busy || !text.trim()} aria-label={t('try.send')}><Send size={19} className="rtl:-scale-x-100" /></Button>
      </form>
    </div>
  );
}
