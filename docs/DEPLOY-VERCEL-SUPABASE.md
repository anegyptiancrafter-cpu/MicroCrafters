# النشر على Vercel + Supabase (دليل سريع)

الواجهة (landing + تسجيل + داشبورد) والـ API (FastAPI + LangGraph) يشتغلوا على Vercel، وكل الحالة
(الطلبات، المخزون، سجل التدقيق، checkpoints الخاصة بـ LangGraph، الفواتير) تتخزن في Postgres على Supabase.
محليًا بدون `DATABASE_URL` يظل كل شيء على SQLite كما كان.

## 1) Supabase
1. أنشئ مشروعًا جديدًا. من **Connect** انسخ **Transaction pooler** (المنفذ `6543`) بالشكل:
   `postgresql://postgres.<ref>:<password>@aws-0-<region>.pooler.supabase.com:6543/postgres`
2. انسخه كما هو من الصفحة (لا تكتب الـ host يدويًا) — هذا هو `DATABASE_URL`.
3. لا حاجة لإنشاء جداول: التطبيق ينشئها تلقائيًا ويفعّل **Row Level Security** عليها، فلا يستطيع
   مفتاح `anon` العام قراءتها.

## 2) المتغيرات (Vercel → Settings → Environment Variables)
| المتغير | القيمة |
|---|---|
| `DATABASE_URL` | رابط الـ Transaction pooler |
| `CONSOLE_AUTH_TOKEN` | سر عشوائي (`openssl rand -hex 32`) لواجهات المشغّل `/api/*` القديمة |
| `DASHBOARD_JWT_SECRET` | سر عشوائي آخر لتوقيع جلسات الداشبورد |
| `CRON_SECRET` | سر عشوائي؛ Vercel Cron يرسله تلقائيًا كـ Bearer |
| `TELEGRAM_BOT_TOKEN`, `OWNER_TELEGRAM_CHAT_ID` | بيانات البوت |
| `TELEGRAM_MODE` | `webhook` |
| `TELEGRAM_WEBHOOK_SECRET` | سر عشوائي (نفس القيمة في `.env` المحلي) |
| `LLM_PROVIDER_ORDER` | ترتيب مزودي الـ LLM، مثلًا `gemini,groq,codiv` |
| `GEMINI_API_KEY` + `GEMINI_COMPAT_MODELS` | Gemini عبر الـ endpoint المتوافق مع OpenAI (يشتغل على Vercel) مثل `gemini-3.5-flash-lite,gemini-3-flash-preview` |
| `GROQ_API_KEY` + `GROQ_MODEL` + `GROQ_FALLBACK_MODELS` | مثل `qwen/qwen3.8-27b` ثم `openai/gpt-oss-120b,openai/gpt-oss-20b` |
| `CODIV_API_KEY` + `CODIV_MODEL` + `CODIV_BASE_URL` | شبكة أمان اختيارية؛ تأكد من الـ base URL من توثيق Codiv |
| `SANDBASE_API_KEY` / `COARENA_*` / `CLOUDFLARE_*` | اختيارية؛ تعمل فقط لو ذُكرت في `LLM_PROVIDER_ORDER` أو تركته فارغًا |
| `ELEVENLABS_API_KEY` | لتحويل الصوت إلى نص (اختياري) |

أي متغير سري يُكتب في Vercel فقط، ولا يُرفع إلى GitHub أبدًا.

## 3) الرفع
- **Framework Preset = Other**. ملف `vercel.json` يبني الواجهة (`web/`) ويجهّز الـ API (`api/index.py`).
- لا يوجد Docker ولا uvicorn على Vercel. التبعيات من `requirements.txt` (مختصرة عمدًا بسبب حد 250MB)،
  وملف `pyproject.toml` مستثنى بـ `.vercelignore`.

## 4) تيليجرام
على Vercel لا يوجد polling. بعد أول نشر سجّل الـ webhook مرة واحدة من جهازك:
```
python scripts/set_webhook.py https://<your-app>.vercel.app/webhook/telegram
```
للرجوع للتشغيل المحلي بالـ polling: `python scripts/set_webhook.py --delete` ثم `TELEGRAM_MODE=polling`.

## 5) المهام المجدولة
الـ scheduler الداخلي (ملخص الصباح، متابعة العربون، المخزون المنخفض) لا يعمل كعملية دائمة على Vercel،
فيستدعيه Vercel Cron على `/api/cron/tick` (معرّف في `vercel.json`). خطة Hobby تسمح بمرة واحدة يوميًا فقط (`30 5 * * *`) — أي أن تذكيرات الموافقات وانتهاء مهلة البطاقات (HITL reminders/expiry) ومتابعة العربون لن تعمل كل دقائق إلا على خطة Pro أو عبر cron خارجي مجاني مثل **cron-job.org**:
- **URL:** `https://<your-app>.vercel.app/api/cron/tick`
- **Method:** `GET`
- **Header:** `Authorization: Bearer <CRON_SECRET>`
- **Schedule:** كل 5 دقائق (`*/5 * * * *`)

## 6) حدود يجب معرفتها
- الحد الأقصى لتنفيذ الدالة 60 ثانية؛ ردود الـ LLM البطيئة قد تقترب منه.
- التسجيل في الداشبورد مفتوح: أي شخص ينشئ حسابًا يرى بيانات المخبز. للإنتاج الحقيقي قيّد التسجيل أو أضف كود دعوة.
- Gemini على Vercel يشتغل فقط عبر `LLM_PROVIDER_ORDER` (يحتوي `gemini`) لأن مكتبة `google-genai` غير مضمّنة في النسخة المختصرة.

## تشغيل محلي مع Postgres
```
set DATABASE_URL=postgresql://...
python -m uvicorn src.api.main:app --port 8000
cd web && npm install && npm run build   # ثم افتح http://localhost:8000/app
```

## الاختبارات
```
pytest -q                                   # SQLite
TEST_DATABASE_URL=postgresql://... pytest -q   # Postgres (يمسح schema public — استخدم قاعدة اختبار فقط!)
```
