# رسالة لصاحبي — إعادة الـ Deployment (Penny v2)

أهلاً يا صاحبي 👋
الدكتور راجع الـ machine learning بتاعنا وطلب تعديلات، فاضطريت أعيد بناء جزء الـ ML كله. عشان كده الـ deployment محتاج يتعمل من جديد. هنا شرح **إيه اللي اتغيّر وليه**، وبعدها **الخطوات اللي عليك**.

---

## 1) الدكتور قال إيه؟
- الداتا فيها **imbalance**: نسبة الـ high-risk كانت **23% في الـ train** و**14% في الـ test**.
- فيه فرق كبير بين **ROC-AUC (0.846)** و**F1 (0.54)**.
- لازم **feature selection**، ولازم نضيف **موديلين كمان**، ولازم نعالج الـ imbalance، وممكن نغير الـ target.
- كمان اعتراض على موضوع "الوقت" (time dependence) في الـ classic ML.

## 2) لقينا إيه بعد ما راجعنا من الأول؟
| # | المشكلة في v1 | ليه كانت مشكلة |
|---|---|---|
| 1 | الـ target كان عتبة volatility **مطلقة** متثبتة على 2000–2023 | نسبة الـ high-risk كانت بتتأرجح من 7% لـ 67% حسب السنة (2008 مقابل 2019)، فالـ train والـ test مش على نفس الـ balance، والـ F1 والـ precision والـ probabilities بتطلع مش قابلة للمقارنة |
| 2 | السعر الخام **`close`** كان feature | السعر بيعرّف الأصل نفسه (كل أصل له مستوى سعر مختلف)، فالموديل بيحفظ عتبة كل أصل، وده نفخ الـ ROC-AUC |
| 3 | الـ validation كان بفاصل 5 أيام بس | الـ label بيبص 21 يوم قدام، فالـ train والـ validation بيتداخلوا (leakage) |
| 4 | الـ tuning كان على ROC-AUC | بيتجاهل الـ imbalance |
| 5 | الـ features فيها `dayofweek` و`month` | time dependence ملهاش لازمة |

## 3) عملنا إيه في v2؟
1. **Target جديد:** `target_high_risk_v2 = 1` لو الـ volatility في الـ 21 يوم الجايين ≥ **1.25 ×** الـ volatility الحالية. النسبة بقت **23.7% train / 22.7% test** وثابتة في كل السنين.
2. شلنا `close`, `dayofweek`, `month`، وضفنا **8 features جديدة** للـ volatility، وعملنا **feature selection**: من 28 لـ **14 feature** (+ 4 dummies لنوع الأصل).
3. **31-day purge** بين الـ train والـ test وبين كل fold في الـ cross-validation.
4. **Walk-forward CV** (4 folds) والـ tuning على **PR-AUC**.
5. جرّبنا علاج الـ imbalance **من غير class weights**: Random Under-sampling و Random Over-sampling و SMOTE و Balanced Random Forest. كلهم بيظبطوا الـ F1 عند threshold 0.5 (من 0.34 لـ 0.50)، بس الـ ROC-AUC (~0.757) والـ F1 بعد ضبط الـ threshold (~0.50) ما بيتغيروش. يعني الفرق بين ROC و F1 **طبيعة المشكلة** (الـ F1 بتقيس الـ positive class بس)، مش imbalance متبقي.
6. **5 موديلات + شبكة عصبية:** Logistic Regression, Random Forest, XGBoost, **LightGBM (جديد)**, **Balanced Random Forest (جديد)**, و MLP كـ deep-learning check (طلع أضعف من الـ trees).

### النتايج (test 2024–2026)
| Model | ROC-AUC | PR-AUC | F1 | Precision | Recall |
|---|---|---|---|---|---|
| LightGBM | 0.757 | 0.504 | 0.501 | 0.402 | 0.664 |
| XGBoost | 0.756 | 0.505 | 0.499 | 0.408 | 0.644 |
| Random Forest | 0.753 | 0.499 | 0.494 | 0.412 | 0.618 |
| Balanced RF | 0.753 | 0.498 | 0.495 | 0.411 | 0.620 |
| Logistic Regression | 0.720 | 0.428 | 0.464 | 0.374 | 0.613 |

الأرقام أقل من القديمة (0.846) **لأن القديمة كانت منفوخة** بسبب `close` والـ target المتحرك. دي الأرقام الحقيقية.

---

## 4) اللي اتغيّر في فولدر `deployment/` (ده اللي يخصك)
| الملف | التغيير |
|---|---|
| `api/train.py` | بيدرّب الـ 5 موديلات الجداد من `data/train_v2.csv` و`test_v2.csv`، والـ hyperparameters متثبتة جواه |
| `api/main.py` | طبقة توافق (explained تحت) |
| `api/requirements.txt` | إضافة `lightgbm` و`imbalanced-learn`، وكل الإصدارات متثبتة على الإصدارات اللي اتجربت |
| `api/Dockerfile` | Python 3.12 بدل 3.11 (عشان الإصدارات الجديدة) |
| `data/train_v2.csv`, `data/test_v2.csv` | **جداد، لازم يكونوا في `deployment/data/`** (الـ Dockerfile بيعمل `COPY data /app/data`) |
| `web/dashboard.json` | اتولّد من جديد بالنتايج الجديدة |
| `web/app.js` | تعديل صغير في اسم عمود الـ CV (4-fold walk-forward) |

### طبقة التوافق في الـ API
الداشبورد (تاب Scenario) لسه بيبعت أسماء features قديمة (`vol_21d`, `vol_5d`, `ret_21d`, `log_ret_1d`) وكانت هترجّع 422 لأن الموديلات الجديدة ما عادتش بتستخدمها. فعملت:
- `vol_21d` ← بيعيد حساب الـ features المشتقة منه (`vol_rel_hist`, `vol_ratio_21_63`) بنفس النسبة.
- باقي الـ inputs القديمة ← بتتتجاهل، وبترجع في الـ response تحت `ignored_overrides` بدل ما يحصل error.
- Slider الـ `drawdown` و `vol_rel_hist` وباقي الـ 14 feature شغالين مباشرة.

---

## 5) الخطوات اللي عليك
1. اسحب الريبو الجديد، وتأكد إن `deployment/data/train_v2.csv` و`test_v2.csv` موجودين (حجمهم ~60MB، تحت حد GitHub 100MB للملف).
2. محلياً:
   ```bash
   cd deployment
   docker compose up --build
   ```
   - الـ **training بيتعمل جوه الـ build** (حوالي 3–5 دقايق على CPU واحد)، والـ container بعدها بيعمل serve بس.
   - الـ dashboard: http://localhost:8080 — الـ API: http://localhost:8000
3. اختبار سريع بعد ما يشتغل:
   ```bash
   curl http://localhost:8000/api/health
   curl http://localhost:8000/api/dashboard | python -m json.tool | head -40   # لازم تلاقي 5 موديلات
   curl -X POST http://localhost:8000/api/predict -H "Content-Type: application/json" \
        -d '{"symbol":"^GSPC","overrides":{"drawdown":-0.2}}'
   ```
   (غيّر الـ `symbol` لأي symbol موجود في `/api/dashboard`.)
4. Railway / Render: أعد الـ deploy للـ service بتاع الـ API **وكمان** الـ dashboard (عشان `dashboard.json` و`app.js` الجداد). متغيّر `PENNY_API` زي ما كان.

## 6) تحذيرات مهمة (أنا مش قادر أتأكد منها من عندي)
- ⚠️ **ما جرّبتش الـ Docker build نفسه ولا الواجهة في متصفح.** جرّبت `train.py` والـ API بـ `TestClient` على Python 3.12 بنفس الإصدارات المتثبتة. لو الـ build فشل، ابعتلي الـ log.
- ⚠️ ملف الموديلات (`models.joblib`) حجمه حوالي **128MB** (الـ Random Forest والـ Balanced RF). لو الـ Render starter (512MB RAM) ضاق، قلّل `n_estimators` في `MODEL_PARAMS` جوه `train.py` لـ 60 مثلاً.
- ⚠️ بعض نصوص الداشبورد لسه بتقول كلام v1 (مثلاً الأسماء/الـ labels في تاب Model Lab بتفترض 3 موديلات). الأرقام صح لأن الـ dashboard.json اتولّد من جديد، بس راجع التاب بنفسك.
- ⚠️ **معنى الـ target اتغيّر:** هو دلوقتي "volatility **spike**" (الـ volatility هتقفز 25% عن النهارده). فلو رفعت الـ volatility الحالية في Scenario، الاحتمال ممكن **ينزل** لأن الـ volatility بترجع لمتوسطها. ده سلوك صح وليس bug، بس لازم يتكتب في النص اللي في الداشبورد (يفضل تغيّر "High-Risk probability" لـ "Volatility-spike probability").
- الـ "consensus" في الـ batch-shock لسه بيعد "2+ من الموديلات"، ومع 5 موديلات الأنسب "3+". تعديل اختياري.

لو حصلت أي مشكلة ابعتلي الـ error وأنا أظبطها 🙏
