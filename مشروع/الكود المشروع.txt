"""
professional_diabetes_gui.py
واجهة سطح مكتب احترافية لمساعد ذكي لمرضى السكري باستخدام Tkinter (Desktop-style dashboard)

تعليمات:
1) ثبت المتطلبات: pip install pandas scikit-learn joblib matplotlib
2) شغّل: python professional_diabetes_gui.py

ملاحظة: مشروع تعليمي ومبسط — لا تعتمد على التنبؤات لقرارات طبية حقيقية.
"""

import os
import sqlite3
from datetime import datetime, timedelta
import joblib
import numpy as np
import pandas as pd
import tkinter as tk
from tkinter import ttk, messagebox, filedialog, simpledialog
from sklearn.ensemble import RandomForestRegressor
from sklearn.model_selection import train_test_split
from sklearn.metrics import mean_absolute_error
import matplotlib
matplotlib.use("TkAgg")
import matplotlib.pyplot as plt
from matplotlib.backends.backend_tkagg import FigureCanvasTkAgg

# ---- إعدادات ملفات ----
DB_PATH = "diabetes.db"
MODEL_PATH = "glucose_model.joblib"

# ---------------- Database & Core Logic ----------------

def init_db():
    """تهيئة قاعدة البيانات وإنشاء الجدول إن لم يكن موجودًا"""
    conn = sqlite3.connect(DB_PATH)
    cur = conn.cursor()
    cur.execute("""
        CREATE TABLE IF NOT EXISTS readings (
            id INTEGER PRIMARY KEY AUTOINCREMENT,
            patient_id TEXT,
            timestamp TEXT,
            glucose REAL,
            carbs REAL,
            insulin REAL,
            activity_level REAL,
            notes TEXT
        )
    """)
    conn.commit()
    conn.close()

def add_reading(patient_id, timestamp, glucose, carbs=0.0, insulin=0.0, activity_level=0.0, notes=None):
    conn = sqlite3.connect(DB_PATH)
    cur = conn.cursor()
    cur.execute(
        "INSERT INTO readings (patient_id, timestamp, glucose, carbs, insulin, activity_level, notes) VALUES (?,?,?,?,?,?,?)",
        (patient_id, timestamp.isoformat(), glucose, carbs, insulin, activity_level, notes)
    )
    conn.commit()
    conn.close()

def get_readings_df(patient_id=None):
    conn = sqlite3.connect(DB_PATH)
    if patient_id:
        df = pd.read_sql_query("SELECT * FROM readings WHERE patient_id = ? ORDER BY timestamp", conn, params=(patient_id,))
    else:
        df = pd.read_sql_query("SELECT * FROM readings ORDER BY timestamp", conn)
    conn.close()
    if not df.empty:
        df["timestamp"] = pd.to_datetime(df["timestamp"])
    return df

# ---------------- Meal suggestions ----------------

MEAL_DB = [
    {"name": "سلطة خضار مع بروتين (دجاج/لحم)", "carbs": 15},
    {"name": "زبادي منخفض الدسم مع مكسرات", "carbs": 20},
    {"name": "تفاحة متوسطة", "carbs": 25},
    {"name": "ساندوتش توست أسمر مع جبن قليل الدسم", "carbs": 30},
    {"name": "بيض مسلوق + خضروات", "carbs": 5},
]

def suggest_meals(current_glucose, max_suggestions=3):
    if current_glucose >= 180:
        candidates = [m for m in MEAL_DB if m["carbs"] <= 20]
    elif current_glucose < 70:
        candidates = sorted(MEAL_DB, key=lambda x: -x["carbs"])
    else:
        candidates = MEAL_DB
    return candidates[:max_suggestions]

# ---------------- Synthetic data generation ----------------

def generate_synthetic_data(n_patients=30, days=14, seed=42):
    np.random.seed(seed)
    rows = []
    for pid in range(1, n_patients + 1):
        base_glucose = np.random.normal(120, 20)
        for day in range(days):
            date = datetime.now() - timedelta(days=(days - day))
            for t in [8, 13, 20]:
                ts = datetime(date.year, date.month, date.day, t, np.random.randint(0,59))
                carbs = max(0, np.random.normal(40 if t==13 else 20, 10))
                insulin = max(0, np.random.normal(4 if carbs>30 else 2, 1))
                activity = max(0, np.random.normal(1 if t==20 else 0.5, 0.5))
                glucose = base_glucose + 0.6*carbs - 10*insulin - 5*activity + np.random.normal(0,10)
                rows.append((f"P{pid}", ts.isoformat(), glucose, carbs, insulin, activity, None))
    df = pd.DataFrame(rows, columns=["patient_id","timestamp","glucose","carbs","insulin","activity_level","notes"])
    df["timestamp"] = pd.to_datetime(df["timestamp"])
    return df

# ---------------- Feature engineering & ML ----------------

def build_features(df, horizon_minutes=180):
    df_sorted = df.sort_values(["patient_id","timestamp"]).reset_index(drop=True)
    features = []
    for idx, row in df_sorted.iterrows():
        pid = row["patient_id"]
        t0 = row["timestamp"]
        t_target = t0 + timedelta(minutes=horizon_minutes)
        future = df_sorted[(df_sorted["patient_id"]==pid) & (df_sorted["timestamp"]>=t_target)]
        if future.empty:
            continue
        target_row = future.iloc[0]
        target_glucose = target_row["glucose"]
        feat = {
            "patient_id": pid,
            "timestamp": t0,
            "glucose_now": row["glucose"],
            "carbs": row["carbs"],
            "insulin": row["insulin"],
            "activity": row["activity_level"],
            "hour": t0.hour,
            "target_glucose": target_glucose,
        }
        features.append(feat)
    feat_df = pd.DataFrame(features)
    if feat_df.empty:
        return pd.DataFrame(), pd.Series()
    X = feat_df[["glucose_now","carbs","insulin","activity","hour"]].copy()
    y = feat_df["target_glucose"].copy()
    return X, y

def train_model_from_df(df, test_size=0.2, random_state=0):
    X, y = build_features(df)
    if X.empty:
        return None, None
    X_train, X_test, y_train, y_test = train_test_split(X, y, test_size=test_size, random_state=random_state)
    model = RandomForestRegressor(n_estimators=100, random_state=random_state)
    model.fit(X_train, y_train)
    preds = model.predict(X_test)
    mae = mean_absolute_error(y_test, preds)
    joblib.dump(model, MODEL_PATH)
    return model, mae

def predict_future_for_patient(patient_id):
    if not os.path.exists(MODEL_PATH):
        return None, "NO_MODEL"
    model = joblib.load(MODEL_PATH)
    df = get_readings_df(patient_id)
    if df.empty:
        return None, "NO_DATA"
    last = df.sort_values("timestamp").iloc[-1]
    Xnew = np.array([[last["glucose"], last["carbs"], last["insulin"], last["activity_level"], last["timestamp"].hour]])
    pred = model.predict(Xnew)[0]
    return pred, None

# ---------------- UI Helpers (Styles & Widgets) ----------------

def make_rounded_rect(canvas, x1, y1, x2, y2, r=20, **kwargs):
    """رسم مستطيل بزوايا دائرية على Canvas (مساعدة لبطاقات الواجهة)."""
    points = [
        x1+r, y1,
        x1+r, y1,
        x2-r, y1,
        x2-r, y1,
        x2, y1,
        x2, y1+r,
        x2, y1+r,
        x2, y2-r,
        x2, y2-r,
        x2, y2,
        x2-r, y2,
        x2-r, y2,
        x1+r, y2,
        x1+r, y2,
        x1, y2,
        x1, y2-r,
        x1, y2-r,
        x1, y1+r,
        x1, y1+r,
        x1, y1
    ]
    return canvas.create_polygon(points, smooth=True, **kwargs)

# ---------------- Main GUI Class ----------------

class ProfessionalDashboard:
    def __init__(self, root):
        self.root = root
        self.root.title("المساعد الذكي لمرضى السكري — لوحة التحكم")
        self.root.geometry("1000x650")
        self.root.minsize(900,600)
        # تطبيق ستايل للواجهة
        self.style = ttk.Style(self.root)
        self.setup_styles()
        init_db()

        # إنشاء الإطار الرئيسي
        self.main_frame = ttk.Frame(self.root)
        self.main_frame.pack(fill="both", expand=True)

        # شريط جانبي + محتوى
        self.sidebar = ttk.Frame(self.main_frame, width=240)
        self.sidebar.pack(side="left", fill="y")
        self.content = ttk.Frame(self.main_frame)
        self.content.pack(side="right", fill="both", expand=True)

        # ملء الشريط الجانبي و رأس المحتوى
        self.build_sidebar()
        self.build_header()
        self.show_dashboard_home()

    def setup_styles(self):
        # ألوان طبية
        primary = "#2E86AB"  # أزرق
        light = "#F5F8FA"
        accent = "#1F618D"
        card = "#FFFFFF"
        self.style.theme_use('default')
        # إعداد Style للأزرار الرئيسية
        self.style.configure("Sidebar.TButton", font=("Segoe UI", 11), background=primary, foreground="white", padding=8)
        self.style.map("Sidebar.TButton",
                       background=[("active", accent)])
        self.style.configure("Card.TFrame", background=card)
        self.style.configure("Header.TLabel", font=("Segoe UI", 16, "bold"), background=light)
        self.style.configure("Title.TLabel", font=("Segoe UI", 12, "bold"))
        self.style.configure("Small.TLabel", font=("Segoe UI", 10))
        self.style.configure("TNotebook", tabposition='nw')
        # Treeview style
        self.style.configure("Treeview.Heading", font=("Segoe UI", 10, "bold"))
        self.style.configure("Treeview", font=("Segoe UI", 10), rowheight=24)

    def build_sidebar(self):
        # شعار بسيط في أعلى الشريط الجانبي
        top = ttk.Frame(self.sidebar)
        top.pack(fill="x", padx=10, pady=18)
        canvas = tk.Canvas(top, width=200, height=60, highlightthickness=0, bg="#FFFFFF")
        canvas.pack()
        # رسم أيقونة طبية بسيطة (قطرة + خط قلب)
        canvas.create_oval(10,10,50,50, fill="#2E86AB", outline="")
        canvas.create_text(30,32, text="💧", font=("Segoe UI", 18))
        canvas.create_text(110,30, text="المساعد الذكي\nلمرضى السكري", anchor="w", font=("Segoe UI",10,"bold"))

        # أزرار الشريط الجانبي
        btns = [
            ("لوحة التحكم", self.show_dashboard_home),
            ("إدارة القراءات", self.show_readings_tab),
            ("التدريب والتنبؤ", self.show_ml_tab),
            ("اقتراح وجبات", self.show_meal_tab),
            ("استيراد/تصدير", self.show_import_export_tab),
            ("حول البرنامج", self.show_about_tab),
            ("خروج", self.root.quit)
        ]
        for text, cmd in btns:
            b = ttk.Button(self.sidebar, text=text, style="Sidebar.TButton", command=cmd)
            b.pack(fill="x", padx=12, pady=6)

    def clear_content(self):
        for w in self.content.winfo_children():
            w.destroy()

    def build_header(self):
        header = ttk.Frame(self.content, padding=(10,10))
        header.pack(fill="x")
        title = ttk.Label(header, text="المساعد الذكي لمرضى السكري — لوحة التحكم", style="Header.TLabel")
        title.pack(side="left")
        # ملاحظات صغيرة على اليمين: حالة النموذج (مدرب/غير مدرب)
        self.model_status_var = tk.StringVar()
        self.update_model_status()
        status_lbl = ttk.Label(header, textvariable=self.model_status_var, style="Small.TLabel")
        status_lbl.pack(side="right")

    def update_model_status(self):
        if os.path.exists(MODEL_PATH):
            self.model_status_var.set("حالة النموذج: مُدَرَّب")
        else:
            self.model_status_var.set("حالة النموذج: غير مدرّب")

    # ---------------- Pages ----------------

    def show_dashboard_home(self):
        self.clear_content()
        # عنوان
        top = ttk.Frame(self.content, padding=12)
        top.pack(fill="x")
        ttk.Label(top, text="مرحبًا — لوحة المعلومات", style="Title.TLabel").pack(anchor="w")
        ttk.Label(top, text="نظرة سريعة على بيانات القراءات والنموذج", style="Small.TLabel").pack(anchor="w", pady=(0,8))

        # ثلاث بطاقات إحصائية أفقياً
        stats_frame = ttk.Frame(self.content)
        stats_frame.pack(fill="x", padx=12, pady=8)

        # بطاقة: عدد المرضى
        card1 = ttk.Frame(stats_frame, style="Card.TFrame", padding=12)
        card1.pack(side="left", expand=True, fill="both", padx=6)
        df = get_readings_df()
        n_patients = df["patient_id"].nunique() if not df.empty else 0
        n_readings = len(df)
        ttk.Label(card1, text="عدد المرضى", style="Title.TLabel").pack(anchor="w")
        ttk.Label(card1, text=str(n_patients), font=("Segoe UI", 22, "bold")).pack(anchor="w", pady=(6,0))
        ttk.Label(card1, text=f"إجمالي القراءات: {n_readings}", style="Small.TLabel").pack(anchor="w", pady=(6,0))

        # بطاقة: آخر قراءة
        card2 = ttk.Frame(stats_frame, style="Card.TFrame", padding=12)
        card2.pack(side="left", expand=True, fill="both", padx=6)
        ttk.Label(card2, text="آخر قراءة مسجلة", style="Title.TLabel").pack(anchor="w")
        if not df.empty:
            last = df.sort_values("timestamp").iloc[-1]
            ttk.Label(card2, text=f"{last['patient_id']} — {last['glucose']:.1f} mg/dL", font=("Segoe UI", 18, "bold")).pack(anchor="w", pady=(6,0))
            ttk.Label(card2, text=f"التاريخ: {last['timestamp']}", style="Small.TLabel").pack(anchor="w")
        else:
            ttk.Label(card2, text="لا توجد بيانات", font=("Segoe UI", 14)).pack(anchor="w", pady=(6,0))

        # بطاقة: حالة النموذج
        card3 = ttk.Frame(stats_frame, style="Card.TFrame", padding=12)
        card3.pack(side="left", expand=True, fill="both", padx=6)
        ttk.Label(card3, text="نموذج التنبؤ", style="Title.TLabel").pack(anchor="w")
        if os.path.exists(MODEL_PATH):
            ttk.Label(card3, text="موديل مُدَرَّب", font=("Segoe UI", 18, "bold")).pack(anchor="w", pady=(6,0))
        else:
            ttk.Label(card3, text="لم يتم تدريب النموذج بعد", font=("Segoe UI", 14)).pack(anchor="w", pady=(6,0))

        # رسم بياني ملخص (آخر 7 أيام متوسط)
        chart_frame = ttk.Frame(self.content)
        chart_frame.pack(fill="both", expand=True, padx=12, pady=12)
        fig, ax = plt.subplots(figsize=(8,3))
        if not df.empty:
            # خذ متوسط يومي لآخر 14 يومًا
            df2 = df.copy()
            df2["date"] = df2["timestamp"].dt.date
            daily = df2.groupby("date")["glucose"].mean().reset_index()
            ax.plot(daily["date"], daily["glucose"], marker="o")
            ax.set_title("متوسط مستوى السكر يوميًا")
            ax.set_ylabel("Glucose (mg/dL)")
        else:
            ax.text(0.5, 0.5, "لا توجد بيانات لعرضها", ha="center", va="center")
        fig.tight_layout()
        canvas = FigureCanvasTkAgg(fig, master=chart_frame)
        canvas.get_tk_widget().pack(fill="both", expand=True)
        canvas.draw()

    def show_readings_tab(self):
        self.clear_content()
        container = ttk.Frame(self.content, padding=10)
        container.pack(fill="both", expand=True)

        # Controls: إضافة قراءة، توليد بيانات تجريبية، تصفية مريض
        ctrl = ttk.Frame(container)
        ctrl.pack(fill="x", pady=6)
        ttk.Button(ctrl, text="إضافة قراءة يدوية", command=self.ui_add_reading).pack(side="left", padx=6)
        ttk.Button(ctrl, text="ملء بيانات تجريبية (5 مرضى × 10 أيام)", command=self.ui_fill_sample).pack(side="left", padx=6)
        ttk.Label(ctrl, text="فلتر patient_id:", style="Small.TLabel").pack(side="left", padx=(20,4))
        self.filter_var = tk.StringVar()
        ent = ttk.Entry(ctrl, textvariable=self.filter_var, width=10)
        ent.pack(side="left")
        ttk.Button(ctrl, text="تطبيق", command=self.refresh_readings_table).pack(side="left", padx=6)
        ttk.Button(ctrl, text="تصدير CSV", command=self.export_readings_csv).pack(side="right", padx=6)

        # جدول القراءات
        table_frame = ttk.Frame(container)
        table_frame.pack(fill="both", expand=True, pady=8)
        cols = ["id","patient_id","timestamp","glucose","carbs","insulin","activity_level","notes"]
        self.tree = ttk.Treeview(table_frame, columns=cols, show="headings", selectmode="browse")
        for c in cols:
            self.tree.heading(c, text=c)
            self.tree.column(c, anchor="center", width=110)
        vsb = ttk.Scrollbar(table_frame, orient="vertical", command=self.tree.yview)
        self.tree.configure(yscrollcommand=vsb.set)
        vsb.pack(side="right", fill="y")
        self.tree.pack(fill="both", expand=True)
        # رسم بياني أسفل الجدول
        chart_container = ttk.Frame(container)
        chart_container.pack(fill="both", expand=True, pady=10)
        self.readings_fig, self.readings_ax = plt.subplots(figsize=(8,3))
        self.reading_canvas = FigureCanvasTkAgg(self.readings_fig, master=chart_container)
        self.reading_canvas.get_tk_widget().pack(fill="both", expand=True)

        # تعبئة الجدول والرسوم
        self.refresh_readings_table()

    def refresh_readings_table(self):
        # مسح الجدول
        for r in self.tree.get_children():
            self.tree.delete(r)
        patient_filter = self.filter_var.get().strip() if hasattr(self, "filter_var") else ""
        df = get_readings_df(patient_filter if patient_filter else None)
        if df.empty:
            # رسم فارغ
            self.readings_ax.clear()
            self.readings_ax.text(0.5, 0.5, "لا توجد بيانات", ha="center", va="center")
            self.reading_canvas.draw()
            return
        for _, row in df.iterrows():
            vals = [row["id"], row["patient_id"], str(row["timestamp"]), f"{row['glucose']:.1f}", f"{row['carbs']:.1f}", f"{row['insulin']:.1f}", f"{row['activity_level']:.2f}", row.get("notes", "")]
            self.tree.insert("", "end", values=vals)
        # رسم كل مريض بلون مختلف
        self.readings_ax.clear()
        for pid in df["patient_id"].unique():
            dfp = df[df["patient_id"]==pid]
            self.readings_ax.plot(dfp["timestamp"], dfp["glucose"], marker="o", label=pid)
        self.readings_ax.set_title("مستويات السكر لكل مريض")
        self.readings_ax.set_ylabel("Glucose")
        self.readings_ax.legend(fontsize=8)
        self.readings_fig.tight_layout()
        self.reading_canvas.draw()

    def ui_add_reading(self):
        # نافذة إدخال بسيطة
        add_win = tk.Toplevel(self.root)
        add_win.title("إضافة قراءة يدوية")
        add_win.geometry("360x320")
        frm = ttk.Frame(add_win, padding=12)
        frm.pack(fill="both", expand=True)
        ttk.Label(frm, text="patient_id:").pack(anchor="w", pady=(6,0))
        pid_var = tk.StringVar()
        ttk.Entry(frm, textvariable=pid_var).pack(fill="x")
        ttk.Label(frm, text="glucose (mg/dL):").pack(anchor="w", pady=(6,0))
        g_var = tk.StringVar()
        ttk.Entry(frm, textvariable=g_var).pack(fill="x")
        ttk.Label(frm, text="carbs (g):").pack(anchor="w", pady=(6,0))
        c_var = tk.StringVar()
        ttk.Entry(frm, textvariable=c_var).pack(fill="x")
        ttk.Label(frm, text="insulin (units):").pack(anchor="w", pady=(6,0))
        i_var = tk.StringVar()
        ttk.Entry(frm, textvariable=i_var).pack(fill="x")
        ttk.Label(frm, text="activity level (0-5):").pack(anchor="w", pady=(6,0))
        a_var = tk.StringVar()
        ttk.Entry(frm, textvariable=a_var).pack(fill="x")
        def do_add():
            try:
                pid = pid_var.get().strip()
                if not pid:
                    raise ValueError("patient_id فارغ")
                glucose = float(g_var.get())
                carbs = float(c_var.get() or 0)
                insulin = float(i_var.get() or 0)
                activity = float(a_var.get() or 0)
                add_reading(pid, datetime.now(), glucose, carbs, insulin, activity, None)
                messagebox.showinfo("نجاح", "تمت إضافة القراءة.")
                add_win.destroy()
                self.refresh_readings_table()
            except Exception as e:
                messagebox.showerror("خطأ", f"فشل الإضافة: {e}")
        ttk.Button(frm, text="إضافة", command=do_add).pack(pady=12)

    def ui_fill_sample(self):
        init_db()
        df = generate_synthetic_data(n_patients=5, days=10)
        conn = sqlite3.connect(DB_PATH)
        df.to_sql("readings", conn, if_exists="append", index=False)
        conn.close()
        messagebox.showinfo("نجاح", "أُضيفت بيانات تجريبية.")
        self.refresh_readings_table()
        self.update_model_status()

    def export_readings_csv(self):
        path = filedialog.asksaveasfilename(defaultextension=".csv", filetypes=[("CSV files","*.csv")])
        if not path:
            return
        df = get_readings_df()
        if df.empty:
            messagebox.showinfo("معلومة", "لا توجد بيانات للتصدير.")
            return
        df.to_csv(path, index=False)
        messagebox.showinfo("نجاح", f"تم تصدير البيانات إلى:\n{path}")

    # ---------------- ML / Predict Tab ----------------
    def show_ml_tab(self):
        self.clear_content()
        frame = ttk.Frame(self.content, padding=12)
        frame.pack(fill="both", expand=True)
        ttk.Label(frame, text="التدريب والتنبؤ", style="Title.TLabel").pack(anchor="w")
        ttk.Label(frame, text="استخدم بياناتك لتدريب نموذج RandomForest للتنبؤ بمستوى السكر بعد 3 ساعات.", style="Small.TLabel").pack(anchor="w", pady=(0,8))
        btn_frame = ttk.Frame(frame)
        btn_frame.pack(fill="x", pady=8)
        ttk.Button(btn_frame, text="تدريب النموذج (باستخدام بيانات DB الحالية)", command=self.ui_train_model).pack(side="left", padx=6)
        ttk.Button(btn_frame, text="حذف النموذج المُخزن", command=self.delete_model_file).pack(side="left", padx=6)
        ttk.Separator(frame, orient="horizontal").pack(fill="x", pady=8)

        # تنبؤ لمريض محدد
        predict_frame = ttk.Frame(frame, padding=8)
        predict_frame.pack(fill="x")
        ttk.Label(predict_frame, text="تنبؤ لمريض محدد", style="Small.TLabel").grid(row=0, column=0, sticky="w")
        pid_var = tk.StringVar()
        ttk.Entry(predict_frame, textvariable=pid_var, width=15).grid(row=0, column=1, padx=6)
        def do_predict():
            pid = pid_var.get().strip()
            if not pid:
                messagebox.showwarning("تنبيه", "أدخل patient_id أولاً.")
                return
            pred, err = predict_future_for_patient(pid)
            if err == "NO_MODEL":
                messagebox.showwarning("تحذير", "لا يوجد نموذج مدرّب. شغّل التدريب أولاً.")
                return
            if err == "NO_DATA":
                messagebox.showinfo("معلومة", "لا توجد قراءات لهذا المريض.")
                return
            # عرض النتيجة مع مؤشر بسيط
            df = get_readings_df(pid)
            last = df.sort_values("timestamp").iloc[-1]
            change = pred - last["glucose"]
            arrow = "↑" if change > 0 else ("↓" if change < 0 else "→")
            messagebox.showinfo("نتيجة التنبؤ", f"توقع بعد 3 ساعات لـ {pid}: {pred:.1f} mg/dL\nالفرق عن آخر قراءة: {change:.1f} mg/dL {arrow}")
        ttk.Button(predict_frame, text="توقع", command=do_predict).grid(row=0, column=2)

    def ui_train_model(self):
        df = get_readings_df()
        if df.empty:
            messagebox.showwarning("تحذير", "لا توجد بيانات في DB. أضف بيانات تجريبية أو قراءات أولاً.")
            return
        # تدريب
        model, mae = train_model_from_df(df)
        if model:
            messagebox.showinfo("انتهى التدريب", f"تم حفظ النموذج. MAE على الاختبار ≈ {mae:.2f} mg/dL")
            self.update_model_status()
        else:
            messagebox.showwarning("تحذير", "لم تتوفر بيانات كافية لبناء ميزات للتدريب.")

    def delete_model_file(self):
        if os.path.exists(MODEL_PATH):
            os.remove(MODEL_PATH)
            messagebox.showinfo("تم", "حُذف ملف النموذج.")
            self.update_model_status()
        else:
            messagebox.showinfo("معلومة", "لا يوجد نموذج محفوظ.")

    # ---------------- Meals Tab ----------------
    def show_meal_tab(self):
        self.clear_content()
        frame = ttk.Frame(self.content, padding=12)
        frame.pack(fill="both", expand=True)
        ttk.Label(frame, text="اقتراح وجبات ذكي", style="Title.TLabel").pack(anchor="w")
        ttk.Label(frame, text="أدخل مستوى السكر الحالي أو استخدم آخر قراءة من قاعدة البيانات لمريض.", style="Small.TLabel").pack(anchor="w", pady=(0,8))
        # خانة لإدخال قيمة السكر أو اختيار مريض
        entry_frame = ttk.Frame(frame)
        entry_frame.pack(fill="x", pady=6)
        ttk.Label(entry_frame, text="patient_id (اختياري):").pack(side="left")
        pid_var = tk.StringVar()
        ttk.Entry(entry_frame, textvariable=pid_var, width=10).pack(side="left", padx=6)
        ttk.Label(entry_frame, text="أو أدخل قيمة السكر (mg/dL):").pack(side="left", padx=(10,4))
        sugar_var = tk.StringVar()
        ttk.Entry(entry_frame, textvariable=sugar_var, width=8).pack(side="left")
        def do_suggest():
            pid = pid_var.get().strip()
            sugar = sugar_var.get().strip()
            if pid:
                df = get_readings_df(pid)
                if df.empty:
                    messagebox.showinfo("معلومة", "لا توجد قراءات لهذا المريض.")
                    return
                last = df.sort_values("timestamp").iloc[-1]
                cur = last["glucose"]
            elif sugar:
                try:
                    cur = float(sugar)
                except:
                    messagebox.showerror("خطأ", "ادخل قيمة رقمية صحيحة لمستوى السكر.")
                    return
            else:
                messagebox.showwarning("تنبيه", "ادخل patient_id أو قيمة السكر.")
                return
            suggestions = suggest_meals(cur)
            # نافذة عرض البطاقات
            self.show_meal_cards(cur, suggestions)
        ttk.Button(entry_frame, text="اقترح وجبات", command=do_suggest).pack(side="left", padx=10)

    def show_meal_cards(self, cur_glucose, suggestions):
        card_win = tk.Toplevel(self.root)
        card_win.title("اقتراح وجبات")
        card_win.geometry("520x360")
        header = ttk.Frame(card_win, padding=10)
        header.pack(fill="x")
        ttk.Label(header, text=f"مستوى السكر: {cur_glucose:.1f} mg/dL", style="Title.TLabel").pack(anchor="w")
        body = ttk.Frame(card_win, padding=10)
        body.pack(fill="both", expand=True)
        # عرض 3 بطاقات أفقية
        for i, s in enumerate(suggestions):
            c = ttk.Frame(body, padding=12, style="Card.TFrame")
            c.grid(row=0, column=i, padx=8, sticky="nsew")
            ttk.Label(c, text=s["name"], font=("Segoe UI", 10, "bold")).pack(anchor="w")
            ttk.Label(c, text=f"~ {s['carbs']} g كربوهيدرات", style="Small.TLabel").pack(anchor="w", pady=(6,0))
            # أيقونة بسيطة
            ico = tk.Canvas(c, width=80, height=50, highlightthickness=0)
            ico.pack(pady=8)
            make_rounded_rect(ico, 4,4,76,46, r=10, fill="#F0F4F8")
            ico.create_text(40,25, text="🍽️", font=("Segoe UI", 18))

    # ---------------- Import/Export & About ----------------
    def show_import_export_tab(self):
        self.clear_content()
        frame = ttk.Frame(self.content, padding=12)
        frame.pack(fill="both", expand=True)
        ttk.Label(frame, text="استيراد / تصدير", style="Title.TLabel").pack(anchor="w")
        ttk.Label(frame, text="تصدير بيانات كاملة أو إنشاء ملف عينة CSV.", style="Small.TLabel").pack(anchor="w", pady=(0,8))
        btns = ttk.Frame(frame)
        btns.pack(fill="x", pady=12)
        ttk.Button(btns, text="تصدير كامل لملف CSV", command=self.export_readings_csv).pack(side="left", padx=8)
        ttk.Button(btns, text="حفظ ملف عينة (10 مرضى × 7 أيام)", command=self.save_sample_csv).pack(side="left", padx=8)

    def save_sample_csv(self):
        path = filedialog.asksaveasfilename(defaultextension=".csv", filetypes=[("CSV files","*.csv")])
        if not path:
            return
        df = generate_synthetic_data(n_patients=10, days=7)
        df.to_csv(path, index=False)
        messagebox.showinfo("نجاح", f"تم حفظ ملف العينة في:\n{path}")

    def show_about_tab(self):
        self.clear_content()
        frame = ttk.Frame(self.content, padding=20)
        frame.pack(fill="both", expand=True)
        ttk.Label(frame, text="حول المساعد الذكي لمرضى السكري", style="Title.TLabel").pack(anchor="w")
        about_txt = (
            "نسخة تعليمية مبسطة: تخزين قراءات السكر، اقتراح وجبات، تدريب نموذج RandomForest، وتوقع مستويات السكر المستقبلية.\n\n"
            "تعليمات:\n - استخدم 'إدارة القراءات' لإضافة أو استيراد بيانات.\n - درّب النموذج قبل إجراء التنبؤات.\n\nملاحظة هامة: هذا المشروع لأغراض تعليمية فقط — لا تعتمد على التنبؤات لاتخاذ قرارات طبية."
        )
        ttk.Label(frame, text=about_txt, wraplength=640, style="Small.TLabel").pack(anchor="w", pady=8)

# ---------------- Main ----------------

def main():
    root = tk.Tk()
    app = ProfessionalDashboard(root)
    root.mainloop()

if __name__ == "__main__":
    main()
