"""
predict_churn.py — Customer Churn Prediction Script
Run from the project root:
    python src/predict_churn.py

Outputs:
    reports/last_prediction.png
    reports/batch_prediction_dashboard.png
    reports/churn_predictions_export.csv
"""

import os, sys, warnings
warnings.filterwarnings('ignore')

# ── MUST be set before any other matplotlib import ────────────────
import matplotlib
matplotlib.use('Agg')

import pandas as pd
import numpy as np
import matplotlib.pyplot as plt
import matplotlib.patches as mpatches
import matplotlib.gridspec as gridspec
import joblib

plt.rcParams['figure.dpi'] = 130
plt.rcParams['font.family'] = 'DejaVu Sans'

# ── Paths ─────────────────────────────────────────────────────────
BASE        = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
MODEL_PATH  = os.path.join(BASE, 'models', 'final_model.joblib')
TRAIN_PATH  = os.path.join(BASE, 'data', 'processed', 'X_train.csv')
REPORTS_DIR = os.path.join(BASE, 'reports')
os.makedirs(REPORTS_DIR, exist_ok=True)

# ── Load artefacts ────────────────────────────────────────────────
model   = joblib.load(MODEL_PATH)
X_train = pd.read_csv(TRAIN_PATH)

print("=" * 60)
print("  Customer Churn Prediction Model")
print("  Model   : Tuned Random Forest")
print("  Metrics : Accuracy 82.0% | Recall 62.5% | F1 55.6% | AUC 83.9%")
print("=" * 60)


# ══════════════════════════════════════════════════════════════════
#  CORE FUNCTIONS
# ══════════════════════════════════════════════════════════════════

def build_feature_row(customer: dict) -> pd.DataFrame:
    """Build the full feature vector from raw user input."""
    d = customer.copy()

    # 1. Tenure Group
    t = d['TenureMonths']
    d['Tenure_Group'] = 'New' if t <= 12 else ('Medium' if t <= 36 else 'Long-term')

    # 2. Spending Category
    mc    = d['MonthlyCharges']
    low_q  = X_train['MonthlyCharges'].quantile(0.33)
    high_q = X_train['MonthlyCharges'].quantile(0.67)
    d['Spending_Category'] = 'Low' if mc <= low_q else ('Medium' if mc <= high_q else 'High')

    # 3. Charge per Tenure Month
    d['ChargePerTenureMonth'] = round(d['MonthlyCharges'] / (d['TenureMonths'] + 1), 2)

    # 4. Service Count
    svc_cols = ['PhoneService','MultipleLines','OnlineSecurity','OnlineBackup',
                'DeviceProtection','TechSupport','StreamingTV','StreamingMovies']
    d['ServiceCount'] = sum(int(d.get(c, 0)) for c in svc_cols)

    # 5. Engagement Risk Index
    def norm(val, col):
        mn, mx = X_train[col].min(), X_train[col].max()
        return 0.0 if mx == mn else (val - mn) / (mx - mn)

    sat_risk     = norm(5 - d['SatisfactionScore'], 'SatisfactionScore')
    support_risk = norm(d['SupportCallsLast90Days'], 'SupportCallsLast90Days')
    contact_risk = norm(d['DaysSinceLastContact'], 'DaysSinceLastContact')
    complaint    = float(d['ComplaintRaised'])

    d['EngagementRiskIndex'] = round(
        sat_risk * 3.0 + complaint * 2.5 + support_risk * 2.5 + contact_risk * 2.0, 3
    )

    # 6. Paperless + Electronic Check interaction
    d['PaperlessElectronic'] = int(
        d['PaperlessBilling'] == 1 and
        str(d['PaymentMethod']).strip().title() == 'Electronic Check'
    )

    return pd.DataFrame([d])


def predict_churn(customer: dict) -> dict:
    row   = build_feature_row(customer)
    prob  = float(model.predict_proba(row)[0, 1])
    pred  = int(model.predict(row)[0])

    if prob >= 0.70:
        risk, rclr = 'HIGH',   '#D32F2F'
        action     = 'Immediate retention intervention recommended'
    elif prob >= 0.40:
        risk, rclr = 'MEDIUM', '#F57C00'
        action     = 'Proactive check-in and satisfaction survey recommended'
    else:
        risk, rclr = 'LOW',    '#388E3C'
        action     = 'Standard engagement — monitor satisfaction score'

    return {
        'probability': round(prob * 100, 1),
        'prediction' : 'WILL CHURN' if pred == 1 else 'WILL STAY',
        'risk'       : risk,
        'risk_color' : rclr,
        'action'     : action,
        'pred_int'   : pred,
        'row'        : row
    }


# ══════════════════════════════════════════════════════════════════
#  VISUALISATION HELPERS
# ══════════════════════════════════════════════════════════════════

def _draw_gauge(ax, prob, risk, rclr):
    for start, end, clr in [
        (0, np.pi*0.4, '#C8E6C9'),
        (np.pi*0.4, np.pi*0.7, '#FFE0B2'),
        (np.pi*0.7, np.pi,   '#FFCDD2')
    ]:
        t = np.linspace(start, end, 100)
        ax.plot(np.cos(t), np.sin(t), lw=18, color=clr, solid_capstyle='butt')

    angle = np.pi * (1 - prob / 100)
    ax.annotate('', xy=(0.72*np.cos(angle), 0.72*np.sin(angle)), xytext=(0, 0),
                arrowprops=dict(arrowstyle='->', color=rclr, lw=3))
    ax.plot(0, 0, 'o', color=rclr, ms=8, zorder=5)
    ax.text(0, -0.25, f'{prob:.1f}%', ha='center', fontsize=22, fontweight='bold', color=rclr)
    ax.text(0, -0.50, 'Churn Probability', ha='center', fontsize=9, color='grey')
    ax.set_xlim(-1.1, 1.1); ax.set_ylim(-0.65, 1.1)
    ax.set_aspect('equal'); ax.axis('off')
    ax.set_title('Risk Gauge', fontweight='bold', fontsize=11)


def _draw_risk_factors(ax, customer):
    factors = {
        'Satisfaction\n(low=bad)' : 6 - float(customer.get('SatisfactionScore', 3)),
        'Support Calls'           : min(float(customer.get('SupportCallsLast90Days',0)) * 2, 5),
        'Complaint Raised'        : float(customer.get('ComplaintRaised', 0)) * 5,
        'Days No Contact'         : min(float(customer.get('DaysSinceLastContact',30)) / 20, 5),
        'Monthly Charges'         : min(float(customer.get('MonthlyCharges',50)) / 20, 5),
        'Short Tenure'            : max(5 - float(customer.get('TenureMonths',12)) / 12, 0),
    }
    names  = list(factors.keys())
    values = list(factors.values())
    colors = ['#EF5350' if v >= 3.5 else '#FFA726' if v >= 2 else '#66BB6A' for v in values]

    bars = ax.barh(names, values, color=colors, edgecolor='white')
    for bar, val in zip(bars, values):
        ax.text(bar.get_width()+0.05, bar.get_y()+bar.get_height()/2,
                f'{val:.1f}', va='center', fontsize=8, fontweight='bold')
    ax.set_xlim(0, 6)
    ax.set_xlabel('Risk Score (0=low, 5=high)', fontsize=8)
    ax.set_title('Individual Risk Factors', fontweight='bold', fontsize=11)
    ax.axvline(3.5, color='red', linestyle='--', lw=0.8, alpha=0.5)
    ax.tick_params(axis='y', labelsize=8)


def _draw_verdict(ax, pred, risk, rclr, prob, act):
    ax.set_facecolor(rclr + '18')
    ax.set_xlim(0,1); ax.set_ylim(0,1); ax.axis('off')
    icon = {'HIGH':'[HIGH]','MEDIUM':'[MED]','LOW':'[LOW]'}[risk]
    ax.text(0.5, 0.88, f'{icon} {risk} RISK', ha='center', fontsize=15,
            fontweight='bold', color=rclr, transform=ax.transAxes)
    ax.text(0.5, 0.70, pred, ha='center', fontsize=13,
            fontweight='bold', color=rclr, transform=ax.transAxes)
    ax.text(0.5, 0.52, f'Probability: {prob:.1f}%', ha='center',
            fontsize=11, color='#333333', transform=ax.transAxes)
    ax.plot([0.05, 0.95], [0.44, 0.44], color=rclr, lw=0.8, alpha=0.4,
            transform=ax.transAxes)
    words, lines, line = act.split(), [], ''
    for w in words:
        if len(line + ' ' + w) > 30: lines.append(line.strip()); line = w
        else: line += ' ' + w
    lines.append(line.strip())
    for i, l in enumerate(lines):
        ax.text(0.5, 0.35 - i*0.11, l, ha='center', fontsize=8.5,
                color='#444444', transform=ax.transAxes)
    ax.set_title('Verdict & Action', fontweight='bold', fontsize=11)


def _draw_profile(ax, customer, row):
    ax.axis('off')
    items = [
        ('Gender',            customer.get('Gender','?')),
        ('Senior Citizen',    'Yes' if customer.get('SeniorCitizen')==1 else 'No'),
        ('Tenure',            f"{customer.get('TenureMonths','?')} mo ({row['Tenure_Group'].values[0]})"),
        ('Contract',          customer.get('ContractType','?')),
        ('Internet',          customer.get('InternetService','?')),
        ('Monthly Charges',   f"${customer.get('MonthlyCharges','?'):.2f} ({row['Spending_Category'].values[0]})"),
        ('Total Charges',     f"${customer.get('TotalCharges','?'):.2f}"),
        ('Satisfaction',      f"{customer.get('SatisfactionScore','?')}/5"),
        ('Support Calls',     str(customer.get('SupportCallsLast90Days','?'))),
        ('Complaint',         'Yes' if customer.get('ComplaintRaised')==1 else 'No'),
        ('Payment Method',    customer.get('PaymentMethod','?')),
        ('Services',          str(int(row['ServiceCount'].values[0]))),
        ('Data Usage',        f"{customer.get('AvgMonthlyDataUsageGB','?'):.1f} GB/mo"),
        ('Avg Calls/mo',      str(customer.get('AvgMonthlyCalls','?'))),
        ('Days Since Contact',f"{customer.get('DaysSinceLastContact','?'):.0f} days"),
        ('Engagement Risk',   f"{float(row['EngagementRiskIndex'].values[0]):.3f}"),
    ]
    cols   = 3
    rows_n = (len(items) + cols - 1) // cols
    col_d  = [items[i*rows_n:(i+1)*rows_n] for i in range(cols)]
    flat   = []
    for r in range(rows_n):
        row_items = []
        for c in range(cols):
            row_items += list(col_d[c][r]) if r < len(col_d[c]) else ['','']
        flat.append(row_items)

    tbl = ax.table(cellText=flat,
                   colLabels=['Feature','Value','Feature','Value','Feature','Value'],
                   cellLoc='left', loc='center')
    tbl.auto_set_font_size(False); tbl.set_fontsize(9); tbl.scale(1, 1.4)
    for c in range(6):
        tbl[(0,c)].set_facecolor('#1565C0'); tbl[(0,c)].set_text_props(color='white', fontweight='bold')
    for r in range(1, rows_n+1):
        for c in [0,2,4]:
            tbl[(r,c)].set_facecolor('#E3F2FD'); tbl[(r,c)].set_text_props(fontweight='bold', color='#0D47A1')
    ax.set_title('Customer Profile Summary', fontweight='bold', fontsize=11, pad=12)


def show_result(customer: dict, result: dict, save_path: str = None):
    prob = result['probability']
    risk = result['risk']
    rclr = result['risk_color']
    pred = result['prediction']
    act  = result['action']
    row  = result['row']

    fig = plt.figure(figsize=(15, 7))
    gs  = gridspec.GridSpec(2, 3, figure=fig, hspace=0.45, wspace=0.35)

    _draw_gauge(fig.add_subplot(gs[0, 0]), prob, risk, rclr)
    _draw_risk_factors(fig.add_subplot(gs[0, 1]), customer)
    _draw_verdict(fig.add_subplot(gs[0, 2]), pred, risk, rclr, prob, act)
    _draw_profile(fig.add_subplot(gs[1, :]), customer, row)

    name = customer.get('CustomerName', 'Customer')
    fig.suptitle(f'Churn Risk Report — {name}', fontsize=15, fontweight='bold', y=1.01)
    plt.tight_layout()

    out = save_path or os.path.join(REPORTS_DIR, 'last_prediction.png')
    plt.savefig(out, bbox_inches='tight', dpi=130)
    plt.close()
    print(f'  Chart saved → {out}')


# ══════════════════════════════════════════════════════════════════
#  BATCH DASHBOARD
# ══════════════════════════════════════════════════════════════════

def batch_dashboard(batch_results: list):
    names = [r['Customer']     for r in batch_results]
    probs = [r['_prob']        for r in batch_results]
    clrs  = [r['_clr']         for r in batch_results]
    sats  = [r['Satisfaction'] for r in batch_results]
    mcs   = [r['Monthly$']     for r in batch_results]
    tens  = [r['TenureMonths'] for r in batch_results]
    risks = [r['Risk']         for r in batch_results]

    fig, axes = plt.subplots(1, 3, figsize=(15, 5))

    bars = axes[0].barh(names, probs, color=clrs, edgecolor='white', height=0.6)
    for bar, p, risk in zip(bars, probs, risks):
        axes[0].text(bar.get_width()+0.5, bar.get_y()+bar.get_height()/2,
                     f'{p:.1f}%  {risk}', va='center', fontsize=9, fontweight='bold')
    axes[0].axvline(50, color='black', linestyle='--', lw=1, alpha=0.4)
    axes[0].set_xlim(0, 115); axes[0].set_xlabel('Churn Probability (%)')
    axes[0].set_title('Churn Probability by Customer', fontweight='bold', fontsize=11)

    axes[1].scatter(sats, probs, c=clrs, s=200, edgecolors='white', linewidths=1.5, zorder=3)
    for name, x, y in zip(names, sats, probs):
        axes[1].annotate(name.split()[0], (x,y), textcoords='offset points', xytext=(6,4), fontsize=8)
    axes[1].set_xlabel('Satisfaction Score (1–5)', fontsize=10)
    axes[1].set_ylabel('Churn Probability (%)', fontsize=10)
    axes[1].set_title('Satisfaction vs Churn Risk', fontweight='bold', fontsize=11)
    axes[1].axhline(50, color='grey', linestyle='--', lw=0.8)
    axes[1].set_xlim(0.5, 5.5); axes[1].set_ylim(0, 100); axes[1].invert_xaxis()

    axes[2].scatter(tens, probs, c=clrs, s=200, edgecolors='white', linewidths=1.5, zorder=3)
    for name, x, y in zip(names, tens, probs):
        axes[2].annotate(name.split()[0], (x,y), textcoords='offset points', xytext=(4,4), fontsize=8)
    axes[2].set_xlabel('Tenure (Months)', fontsize=10)
    axes[2].set_ylabel('Churn Probability (%)', fontsize=10)
    axes[2].set_title('Tenure vs Churn Risk', fontweight='bold', fontsize=11)
    axes[2].axhline(50, color='grey', linestyle='--', lw=0.8); axes[2].set_ylim(0, 100)

    handles = [
        mpatches.Patch(color='#D32F2F', label='HIGH Risk'),
        mpatches.Patch(color='#F57C00', label='MEDIUM Risk'),
        mpatches.Patch(color='#388E3C', label='LOW Risk')
    ]
    fig.legend(handles=handles, loc='lower center', ncol=3, fontsize=10, bbox_to_anchor=(0.5,-0.04))
    fig.suptitle('Batch Churn Risk Dashboard', fontsize=14, fontweight='bold')
    plt.tight_layout()

    out = os.path.join(REPORTS_DIR, 'batch_prediction_dashboard.png')
    plt.savefig(out, bbox_inches='tight', dpi=130)
    plt.close()
    print(f'  Dashboard saved → {out}')


# ══════════════════════════════════════════════════════════════════
#  CUSTOMER DATA  — Edit this section with your customers
# ══════════════════════════════════════════════════════════════════

CUSTOMERS = [
    {
        'CustomerName':'John Smith',
        'Gender':'Male','SeniorCitizen':1,'Partner':0,'Dependents':0,
        'TenureMonths':4,'PhoneService':1,'MultipleLines':1,
        'InternetService':'Fiber Optic','OnlineSecurity':0,'OnlineBackup':0,
        'DeviceProtection':0,'TechSupport':0,'StreamingTV':1,'StreamingMovies':1,
        'ContractType':'Month-To-Month','PaperlessBilling':1,
        'PaymentMethod':'Electronic Check','MonthlyCharges':92.50,'TotalCharges':370.00,
        'SupportCallsLast90Days':4,'ComplaintRaised':1,
        'AvgMonthlyDataUsageGB':85.0,'AvgMonthlyCalls':95,
        'SatisfactionScore':1.5,'DaysSinceLastContact':60.0
    },
    {
        'CustomerName':'Priya Sharma',
        'Gender':'Female','SeniorCitizen':0,'Partner':1,'Dependents':1,
        'TenureMonths':48,'PhoneService':1,'MultipleLines':0,
        'InternetService':'Dsl','OnlineSecurity':1,'OnlineBackup':1,
        'DeviceProtection':1,'TechSupport':1,'StreamingTV':0,'StreamingMovies':0,
        'ContractType':'Two Year','PaperlessBilling':0,
        'PaymentMethod':'Bank Transfer (Automatic)','MonthlyCharges':45.00,'TotalCharges':2160.00,
        'SupportCallsLast90Days':0,'ComplaintRaised':0,
        'AvgMonthlyDataUsageGB':22.0,'AvgMonthlyCalls':85,
        'SatisfactionScore':4.5,'DaysSinceLastContact':8.0
    },
    {
        'CustomerName':'Carlos Mendez',
        'Gender':'Male','SeniorCitizen':0,'Partner':0,'Dependents':0,
        'TenureMonths':14,'PhoneService':1,'MultipleLines':1,
        'InternetService':'Fiber Optic','OnlineSecurity':0,'OnlineBackup':0,
        'DeviceProtection':0,'TechSupport':0,'StreamingTV':1,'StreamingMovies':1,
        'ContractType':'Month-To-Month','PaperlessBilling':1,
        'PaymentMethod':'Electronic Check','MonthlyCharges':78.00,'TotalCharges':1092.00,
        'SupportCallsLast90Days':2,'ComplaintRaised':0,
        'AvgMonthlyDataUsageGB':110.0,'AvgMonthlyCalls':120,
        'SatisfactionScore':2.5,'DaysSinceLastContact':35.0
    },
    {
        'CustomerName':'Sarah Lee',
        'Gender':'Female','SeniorCitizen':1,'Partner':1,'Dependents':0,
        'TenureMonths':62,'PhoneService':1,'MultipleLines':0,
        'InternetService':'5G Home','OnlineSecurity':1,'OnlineBackup':1,
        'DeviceProtection':1,'TechSupport':1,'StreamingTV':1,'StreamingMovies':1,
        'ContractType':'One Year','PaperlessBilling':1,
        'PaymentMethod':'Credit Card (Automatic)','MonthlyCharges':88.00,'TotalCharges':5456.00,
        'SupportCallsLast90Days':1,'ComplaintRaised':0,
        'AvgMonthlyDataUsageGB':65.0,'AvgMonthlyCalls':78,
        'SatisfactionScore':3.5,'DaysSinceLastContact':20.0
    },
    {
        'CustomerName':'Ahmed Hassan',
        'Gender':'Male','SeniorCitizen':0,'Partner':0,'Dependents':0,
        'TenureMonths':2,'PhoneService':1,'MultipleLines':0,
        'InternetService':'Fiber Optic','OnlineSecurity':0,'OnlineBackup':0,
        'DeviceProtection':0,'TechSupport':0,'StreamingTV':0,'StreamingMovies':0,
        'ContractType':'Month-To-Month','PaperlessBilling':1,
        'PaymentMethod':'Electronic Check','MonthlyCharges':99.00,'TotalCharges':198.00,
        'SupportCallsLast90Days':5,'ComplaintRaised':1,
        'AvgMonthlyDataUsageGB':30.0,'AvgMonthlyCalls':40,
        'SatisfactionScore':1.0,'DaysSinceLastContact':75.0
    },
]


# ══════════════════════════════════════════════════════════════════
#  MAIN
# ══════════════════════════════════════════════════════════════════

if __name__ == '__main__':
    print(f'\n{"─"*60}')
    print('  INDIVIDUAL PREDICTIONS')
    print(f'{"─"*60}')

    batch_results = []

    for c in CUSTOMERS:
        r = predict_churn(c)
        icon = {'HIGH':'[HIGH]','MEDIUM':'[MED] ','LOW':'[LOW] '}[r['risk']]
        print(f"\n  {icon} {c['CustomerName']}")
        print(f"         Prediction   : {r['prediction']}")
        print(f"         Probability  : {r['probability']:.1f}%")
        print(f"         Risk Level   : {r['risk']}")
        print(f"         Action       : {r['action']}")

        batch_results.append({
            'Customer'    : c['CustomerName'],
            'Prediction'  : r['prediction'],
            'ChurnProb%'  : f"{r['probability']}%",
            'Risk'        : r['risk'],
            'TenureMonths': c['TenureMonths'],
            'Contract'    : c['ContractType'],
            'Satisfaction': c['SatisfactionScore'],
            'Monthly$'    : c['MonthlyCharges'],
            'Action'      : r['action'],
            '_prob'       : r['probability'],
            '_clr'        : r['risk_color'],
        })

    # Save individual report for first customer
    print(f'\n{"─"*60}')
    print('  GENERATING CHARTS')
    print(f'{"─"*60}')
    result_first = predict_churn(CUSTOMERS[0])
    show_result(CUSTOMERS[0], result_first)
    batch_dashboard(batch_results)

    # Export CSV
    df = pd.DataFrame([{
        'Customer'           : r['Customer'],
        'Prediction'         : r['Prediction'],
        'ChurnProbability%'  : r['ChurnProb%'],
        'RiskLevel'          : r['Risk'],
        'TenureMonths'       : r['TenureMonths'],
        'ContractType'       : r['Contract'],
        'SatisfactionScore'  : r['Satisfaction'],
        'MonthlyCharges'     : r['Monthly$'],
        'RecommendedAction'  : r['Action']
    } for r in batch_results])

    csv_path = os.path.join(REPORTS_DIR, 'churn_predictions_export.csv')
    df.to_csv(csv_path, index=False)
    print(f'  CSV saved       → {csv_path}')

    print(f'\n{"="*60}')
    print('  ALL DONE — Check reports/ folder for outputs')
    print(f'{"="*60}')
