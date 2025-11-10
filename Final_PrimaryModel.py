import numpy as np
import pandas as pd
import statsmodels.api as sm
import statsmodels.formula.api as smf
from statsmodels.formula.api import ols
from statsmodels.formula.api import mixedlm
import matplotlib.pyplot as plt
import re

# Change as per Database
COL_BHID = "BHID"              
COL_SALES = "SALES_DOLLAR"     
COL_SEGMENT = "HIGH_LOW"       
DB = pd.read_excel("Database.xlsx", engine='openpyxl')

DB = DB[DB[COL_SEGMENT] != 0]
DB['Segment2'] = DB[COL_SEGMENT]
DB['Segment'] = DB[COL_BHID].astype(str) + "-" + DB['Segment2'].astype(str)

# Intercept, Dummy, Index Flags
Step2_icpt = 1
Dummy_Flag = 1
Index_Flag = 1

DB['SALE_AVG'] = pd.to_numeric(DB[COL_SALES], errors='coerce')
DB = DB.sort_values(by=[COL_BHID, 'MONTH'])

# Final Variable (Change as per Database)
spend_cols = [
    'TM_PDE_SPND', 'TM_F2F_PDE_SPND', 'TM_VIRTUAL_PDE_SPND', 'PM_PDE_SPND',                       
    'TOTAL_PDE_SPND', 'SPKR_SPND', 'APT_RT_SPND', 'ONC_LIVE_RT_SPND',                   
    'TRGT_ONC_RT_SPND', 'ROUNDTABLE_SPND', 'HCP_PROG_BNR_SPND', 'HCP_BRANDED_PS_CLICKS_SPND', 'HCP_UNBRANDED_PS_CLICKS_SPND',       
    'TOTAL_HCP_PS_CLICKS_SPND', 'DMD_TRIGGER_SPND', 'eMD_SPND'                            
]
for i, col in enumerate(spend_cols, 1):
    DB[f'var{i}'] = pd.to_numeric(DB[col], errors='coerce')

DB['var17'] = DB['var16'] + DB['var15'] + DB['var11'] + DB['var14']
DB['var18'] = DB['var5'] + DB['var6'] + DB['var10']
DB['var19'] = DB['var18'] + DB['var17']  

min_vec = [0.3] * 19
max_vec = [0.7] * 19
min_vec_alpha = [0.3] * 19
max_vec_alpha = [0.7] * 19
max_vec_alpha[18] = 0.45

# Change the range as per variables
Est_vector = list(range(1, 20))
Est_vector_ad_1 = Est_vector.copy()

DB.rename(columns={'MONTH': 'Month_No'}, inplace=True)
MONTH_ID = sorted(DB['Month_No'].dropna().unique())
MONTH = list(range(1, len(MONTH_ID) + 1))
Month_set = pd.DataFrame({
    'MONTH_ID': MONTH_ID,
    'MONTH': MONTH
})
DB = pd.merge(DB, Month_set, how='left', left_on='Month_No', right_on='MONTH_ID')
DB = DB.sort_values(by=[COL_BHID, 'MONTH'])

# Adtsock Function
def adstock_1(Short_DB, i, k):
    Short_DB = Short_DB.copy()

    var_col = f"var{i}"
    vads_col = f"Vads{i}"
    vads_1_col = f"Vads_1{i}"
    
    Short_DB[vads_col] = Short_DB[var_col]
    Short_DB[vads_1_col] = Short_DB[var_col]

    if 1 in Short_DB['MONTH'].values:
        subset = Short_DB[Short_DB['MONTH'] <= 5]
        segment_mean = subset.groupby('Segment')[var_col].mean().reset_index()
        segment_mean.rename(columns={var_col: 'segment_avg'}, inplace=True)
        month1_df = Short_DB[Short_DB['MONTH'] == 1].copy()
        month1_df = pd.merge(month1_df, segment_mean, on='Segment', how='left')
        month1_df[vads_col] = (k * month1_df['segment_avg'] / (1 - k)) + month1_df[var_col]
        month1_df[vads_1_col] = month1_df[vads_col]
        Short_DB.loc[Short_DB['MONTH'] == 1, vads_col] = month1_df[vads_col].values
        Short_DB.loc[Short_DB['MONTH'] == 1, vads_1_col] = month1_df[vads_1_col].values

    max_month = Short_DB['MONTH'].max()
    ads = [k ** a for a in range(1, max_month)]

    for m in range(1, max_month):
        prev_col = f"prev_{m}"
        shifted = Short_DB[vads_1_col].shift(m) * ads[m - 1]
        Short_DB[prev_col] = shifted.where(Short_DB['MONTH'] > m, 0)
        Short_DB[vads_col] += Short_DB[prev_col].fillna(0)
        Short_DB.drop(columns=[prev_col], inplace=True)

    Short_DB.drop(columns=[vads_1_col], inplace=True)

    return Short_DB

# Loop starts
results = []

for i in Est_vector:
    var_col = f"var{i}"
    vads_col = f"Vads{i}"
    Short_DB = DB[["MONTH", "Segment", "SALE_AVG", var_col]].copy()
    Short_DB = Short_DB.sort_values(by=["Segment", "MONTH"])
    Short_DB[vads_col] = pd.to_numeric(Short_DB[var_col], errors='coerce')

    for k in np.arange(0.3, 0.75, 0.05):
        k = round(k, 2)
        if not (min_vec[i-1] <= k <= max_vec[i-1]):
            continue

        temp_db = Short_DB.copy()
        if i in Est_vector_ad_1:
            temp_db = adstock_1(temp_db, i, k)

        base_vads = temp_db[vads_col].values

        for j in np.arange(0.3, 0.75, 0.05):
            j = round(j, 2)
            if not (min_vec_alpha[i-1] <= j <= max_vec_alpha[i-1]):
                continue

            vads_trans = np.power(base_vads, j)
            temp_db[vads_col] = vads_trans

            formula = f"SALE_AVG ~ {vads_col}"
            model = ols(formula, data=temp_db).fit()

            cf = model.params[vads_col]
            SSE = sum(model.resid ** 2)
            Rsquare = model.rsquared
            P_value = model.pvalues[vads_col]
            Iter = f"Alpha_{j:.2f}_adstock_{k:.2f}"
            Var = f"Var_{i}"

            results.append([Var, Iter, cf, SSE, Rsquare, P_value])

            # Optional Line to check Progress
            print(f"Variable {i} | Alpha: {j} | Adstock: {k}")
                    
Model_pars = pd.DataFrame(results, columns=["Var", "Iter", "cf", "SSE", "Rsquare", "P_value"])
Model_pars.columns = ["Var", "Iter", "Beta", "SSE", "Rsquare", "P_value"]

Model_pars["SSE"] = pd.to_numeric(Model_pars["SSE"], errors='coerce')
LSSE = Model_pars.groupby("Var", as_index=False)["SSE"].min()
LSSE.rename(columns={"SSE": "SSE_min"}, inplace=True)
Model_pars_merged = pd.merge(Model_pars, LSSE, on="Var")
Use_Pars = Model_pars_merged[Model_pars_merged["SSE"] == Model_pars_merged["SSE_min"]].copy()

Use_Pars["Alpha"] = Use_Pars["Iter"].str[6:10].astype(float)
Use_Pars["Adstock"] = Use_Pars["Iter"].str[19:23].astype(float)
Use_Pars = Use_Pars[["Var", "Beta", "Alpha", "Adstock"]]

# Transformation Function
def transformation_1(DB, i, Use_Pars):
    DB = DB.sort_values(by=["Segment", "MONTH"]).reset_index(drop=True)
    
    var_name = f"var{i}"
    vads_name = f"Vads{i}"
    vads_1_name = f"Vads_1{i}"  
    row = Use_Pars[Use_Pars["Var"] == f"Var_{i}"]
    if row.empty:
        raise ValueError(f"Parameters for Var_{i} not found in Use_Pars.")   
    ad_use = row["Adstock"].values[0]
    alpha = row["Alpha"].values[0]
    beta = row["Beta"].values[0]    
    DB[vads_name] = DB[var_name].copy()
    DB[vads_1_name] = DB[var_name].copy()   
    base_mean = DB[DB["MONTH"] <= 5].groupby("Segment")[vads_name].mean()
    segment_map = base_mean.to_dict()    
    for idx in DB[DB["MONTH"] == 1].index:
        seg = DB.at[idx, "Segment"]
        mean_val = segment_map.get(seg, 0)
        DB.at[idx, vads_name] = (ad_use * mean_val / (1 - ad_use)) + DB.at[idx, var_name]
        DB.at[idx, vads_1_name] = DB.at[idx, vads_name]    
    ads = [ad_use ** a for a in range(1, DB["MONTH"].max())]    
    for m, weight in enumerate(ads, start=1):
        prev_col = f"prev_{m}"
        DB[prev_col] = 0.0
        DB[prev_col] = DB.groupby("Segment")[vads_1_name].shift(m).fillna(0) * weight        
        DB[prev_col] = np.where(DB["MONTH"] > m, DB[prev_col], 0)
        DB[vads_name] += DB[prev_col]
        DB.drop(columns=[prev_col], inplace=True)
    
    DB.drop(columns=[vads_1_name], inplace=True)
    DB[vads_name] = beta * (DB[vads_name] ** alpha)
    
    return DB
  
for i in Est_vector:
    if i in Est_vector_ad_1:
        DB = transformation_1(DB, i, Use_Pars)

# Change the Est_vector according to the variables
DB["TOTPRG_1"] = 0
Est_vector_1 = [19]

for i in Est_vector_1:
    DB["TOTPRG_1"] += DB[f"Vads{i}"]

# Dummy file merge
DB = pd.merge(DB, pd.read_excel("DummySchema.xlsx"), on="MONTH", how="left")

fuseF = "SALE_AVG ~ TOTPRG_1"
if Dummy_Flag == 1:
    for i in range(1, 5):
        fuseF += f" + D{i}"

if Index_Flag == 1:
    index_vars = [col for col in DB.columns if re.match(r"Dv\\d+", col)]
    for idx_var in index_vars:
        fuseF += f" + {idx_var}"

if Step2_icpt == 0:
    fuseF += " + 0"

DB["R_Segment"] = DB["Segment2"].astype(str)
model = smf.mixedlm(fuseF, data=DB, groups=DB["R_Segment"])
result = model.fit()

P_coef_dict = result.random_effects
P_coef_df = pd.DataFrame(P_coef_dict).T.reset_index()
P_coef_df.columns = ["R_Segment", "Intercept"]

DB_ad = pd.merge(DB, P_coef_df, on="R_Segment", how="left")
DB_ad["SALE_QTY_ADJ"] = DB_ad["SALE_AVG"]

fe = result.fe_params
if Dummy_Flag == 1:
    for i in range(1, 5):
        DB_ad["SALE_QTY_ADJ"] -= DB_ad[f"D{i}"] * fe[f"D{i}"]

if Index_Flag == 1:
    for idx_var in index_vars:
        if idx_var in fe:
            DB_ad["SALE_QTY_ADJ"] -= DB_ad[idx_var] * fe[idx_var]

if Step2_icpt == 1:
    DB_ad["SALE_QTY_ADJ"] -= DB_ad["Intercept"]

fixed_intercept = fe.get("Intercept", 0)
DB_ad["Predicted_Base"] = fixed_intercept + DB_ad["Intercept"]
for i in range(1, 5):
    DB_ad["Predicted_Base"] += DB_ad[f"D{i}"] * fe[f"D{i}"]

if Index_Flag == 1:
    for idx_var in index_vars:
        if idx_var in fe :
            DB_ad["Predicted_Base"] += DB_ad[idx_var] * fe[idx_var]

DB_ad["mImpac_Sales_1"] = DB_ad["TOTPRG_1"] * fe["TOTPRG_1"]
DB_ad["Predicted_sales"] = DB_ad["Predicted_Base"] + DB_ad["mImpac_Sales_1"]

Total_Sales = DB_ad["SALE_AVG"].sum()
print("Base / Total:", (DB_ad["SALE_AVG"] - DB_ad["mImpac_Sales_1"]).sum() / Total_Sales)
print("Impact / Total:", DB_ad["mImpac_Sales_1"].sum() / Total_Sales)
print("Base Total:", (DB_ad["SALE_AVG"] - DB_ad["mImpac_Sales_1"]).sum())
print("Impact Total:", DB_ad["mImpac_Sales_1"].sum())
print("Sum Predicted Base:", DB_ad["Predicted_Base"].sum())
print("Sum Predicted Sales:", DB_ad["Predicted_sales"].sum())

df_mnthly = DB_ad.groupby("Month_No")[["SALE_AVG", "Predicted_sales", "Predicted_Base", "mImpac_Sales_1"]].sum().reset_index()
df_mnthly.to_csv("Trend_1.csv", index=False)

plt.figure(figsize=(12, 6))

plt.plot(df_mnthly["Month_No"], df_mnthly["SALE_AVG"], label="Actual Sales", color="black", linewidth=2)
plt.plot(df_mnthly["Month_No"], df_mnthly["Predicted_sales"], label="Predicted Sales", color="blue", linestyle="--", linewidth=2)
plt.plot(df_mnthly["Month_No"], df_mnthly["Predicted_Base"], label="Base Sales", color="red", linestyle=":", linewidth=2)
plt.plot(df_mnthly["Month_No"], df_mnthly["mImpac_Sales_1"], label="Impact Sales", color="green", linestyle="dashdot", linewidth=2)
plt.title("Monthly Sales Trend with Base and Impact", fontsize=16, fontweight="bold")
plt.xlabel("Month", fontsize=12)
plt.ylabel("Sales Value", fontsize=12)
plt.legend(title="Legend")
plt.grid(True)
plt.tight_layout()
plt.show()

############################################################



input_str = input("Enter variable numbers separated by commas (e.g., 17,18,19): ")
ip_list = [int(x.strip()) for x in input_str.split(",")]
iter=0
DB_ad['STEP1_DEPENDENT'] = DB_ad['mImpac_Sales_1']
results_list = []
saved_iters = {}  # Dictionary to store DB_loop for specific iterations

def calculate_mroi(DB_original, var_id, temp_pars, segment_betas):
    DB = DB_original.copy()
    raw_col = f"var{var_id}"
    vads_col = f"Vads{var_id}"
    
    DB[raw_col] = DB[raw_col] * 1.01

    DB_trans = transformation_1(DB.copy(), var_id, temp_pars)
    DB_orig_trans = transformation_1(DB_original.copy(), var_id, temp_pars)

    DB_trans["R_Segment"] = DB_trans["Segment2"].astype(str)
    DB_orig_trans["R_Segment"] = DB_orig_trans["Segment2"].astype(str)

    DB_trans["Impact_New"] = DB_trans.apply(
        lambda row: row[vads_col] * segment_betas.get(str(row["R_Segment"]), 0), axis=1
    )
    DB_orig_trans["Impact_Orig"] = DB_orig_trans.apply(
        lambda row: row[vads_col] * segment_betas.get(str(row["R_Segment"]), 0), axis=1
    )

    incremental_impact = DB_trans["Impact_New"].sum() - DB_orig_trans["Impact_Orig"].sum()
    incremental_spend = (DB_original[raw_col] * 0.01).sum()

    mroi = incremental_impact / incremental_spend if incremental_spend != 0 else 0
    return mroi


def run_direction(fixed_list, loop_var):
    global iter
    
    fixed_params = Use_Pars[Use_Pars["Var"].isin([f"Var_{v}" for v in fixed_list])]
    DB_fixed = DB_ad.copy()

    for v in fixed_list:
        DB_fixed = transformation_1(DB_fixed, v, Use_Pars)

    for alpha in np.arange(0.3, 0.75, 0.05):
        alpha = round(alpha, 2)
        if min_vec_alpha[loop_var - 1] <= alpha <= max_vec_alpha[loop_var - 1]:
            for adstock in np.arange(0.3, 0.75, 0.05):
                adstock = round(adstock, 2)
                if min_vec[loop_var - 1] <= adstock <= max_vec[loop_var - 1]:
                    iter=iter+1
                    iter_key = f"Alpha_{alpha:.2f}_adstock_{adstock:.2f}"
                    row = Model_pars[
                        (Model_pars["Var"] == f"Var_{loop_var}") &
                        (Model_pars["Iter"] == iter_key)
                    ]
                    beta = float(row["Beta"].values[0])

                    temp_use_pars = pd.DataFrame([{
                        "Var": f"Var_{loop_var}",
                        "Alpha": alpha,
                        "Adstock": adstock,
                        "Beta": beta
                    }])

                    DB_loop = transformation_1(DB_fixed.copy(), loop_var, temp_use_pars)
                    DB_loop["R_Segment"] = DB_loop["Segment2"].astype(str)

                    all_vars = fixed_list + [loop_var]
                    formula = "STEP1_DEPENDENT ~ " + " + ".join([f"Vads{v}" for v in all_vars])

                    model = smf.mixedlm(formula, data=DB_loop, groups=DB_loop["R_Segment"])
                    result = model.fit()
                    fe = result.fe_params

                    seg_coeffs = {}
                    total_impact = {}

                    for v in fixed_list:
                        beta_est = fe.get(f"Vads{v}", 0)
                        DB_loop[f"impact_{v}"] = DB_loop[f"Vads{v}"] * beta_est
                        total_impact[v] = DB_loop[f"impact_{v}"].sum()
                        seg_coeffs[v] = {
                            seg: float(beta_est + result.random_effects[seg].get(f"Vads{v}", 0))
                            for seg in result.random_effects
                        }

                    beta_loop_est = fe.get(f"Vads{loop_var}", 0)
                    DB_loop["impact_loop"] = DB_loop[f"Vads{loop_var}"] * beta_loop_est
                    total_impact[loop_var] = DB_loop["impact_loop"].sum()
                    seg_coeffs[loop_var] = {
                        seg: float(beta_loop_est + result.random_effects[seg].get(f"Vads{loop_var}", 0))
                        for seg in result.random_effects
                    }

                    if iter == 10:
                        saved_iters[f"step1_iter{iter}"] = DB_loop.copy()
                    # Access this using saved_iters["step1_iter10"]

                    result_row = {
                        "Iter": iter,
                        "Looping_var": f"var{loop_var}",
                        f"var{loop_var}(alpha,adstock,beta)": (alpha, adstock, beta_loop_est)
                    }

                    for v in fixed_list:
                        row_fixed = Use_Pars[Use_Pars["Var"] == f"Var_{v}"].iloc[0]
                        result_row[f"var{v}_contribution"] = total_impact[v]
                        result_row[f"var{v}(alpha,adstock,beta)"] = (
                            row_fixed["Alpha"], row_fixed["Adstock"], row_fixed["Beta"]
                        )
                        result_row[f"var{v}(segment wise coeff)"] = seg_coeffs[v]

                    result_row[f"var{loop_var}_contribution"] = total_impact[loop_var]
                    result_row[f"var{loop_var}(segment wise coeff)"] = seg_coeffs[loop_var]

                    try:
                        all_vars = fixed_list + [loop_var]
                        temp_use_pars = []
                        beta_dict = {}

                        for v in all_vars:
                            if v == loop_var:
                                a, d, b = alpha, adstock, beta
                            else:
                                row_fixed = Use_Pars[Use_Pars["Var"] == f"Var_{v}"].iloc[0]
                                a, d, b = row_fixed["Alpha"], row_fixed["Adstock"], row_fixed["Beta"]
                            temp_use_pars.append({"Var": f"Var_{v}", "Alpha": a, "Adstock": d, "Beta": b})
                            beta_dict[v] = seg_coeffs[v]  

                        temp_use_pars_df = pd.DataFrame(temp_use_pars)
                        DB_trans = DB_ad.copy()
                        for v in all_vars:
                            DB_trans = transformation_1(DB_trans, v, temp_use_pars_df)

                        for v in all_vars:
                            mroi_val = calculate_mroi(DB_trans, v, temp_use_pars_df, beta_dict[v])
                            result_row[f"var{v}_mROI"] = mroi_val

                    except Exception as e:
                        print(f"mROI error in iteration {result_row['Iter']} (var{loop_var}): {e}")
                        for v in all_vars:
                            result_row[f"var{v}_mROI"] = 0

                    results_list.append(result_row)

                    print(f"\nIteration {result_row['Iter']} | Looping var: var{loop_var} | alpha: {alpha}, adstock: {adstock}")
                    print(f"    Contribution var{loop_var}: {total_impact[loop_var]:,.2f}")
                    for v in fixed_list:
                        print(f"    Contribution var{v}: {total_impact[v]:,.2f}")
                    for v in all_vars:
                        mroi_val = result_row.get(f"var{v}_mROI", 0)
                        print(f"    mROI var{v}: {mroi_val:.2f}")
                    print(f"    Segment Coefficients:")
                    for v in all_vars:
                        print(f"        var{v}:")
                        for seg, coeff in seg_coeffs[v].items():
                            print(f"            Segment {seg}: {coeff:.4f}")


for looping_var in ip_list:
    fixed_list = [v for v in ip_list if v != looping_var]
    run_direction(fixed_list, looping_var)

final_results_df = pd.DataFrame(results_list)
for col in final_results_df.columns:
    if col.endswith("(alpha,adstock,beta)"):
        final_results_df[col] = final_results_df[col].apply(lambda x: f"{x[0]},{x[1]},{x[2]}")

filename = f"generalized1_contributions_var{'_'.join(map(str, ip_list))}.xlsx"
final_results_df.to_excel(filename, index=False)
print(f"\nSaved results to: {filename}")



