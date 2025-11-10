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
