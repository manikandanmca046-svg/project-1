import pandas as pd
import matplotlib.pyplot as plt
from scipy.stats import ttest_ind, chi2_contingency

# --- Step 1: Load dataset ---
data = pd.read_csv("flight_dataset.csv")
df = pd.DataFrame(data)

# --- Step 2: Separate delays by airline ---
delays_airalpha = df[df['Airline'] == 'AirAlpha']['Delay_min']
delays_betaair = df[df['Airline'] == 'BetaAir']['Delay_min']

# --- Step 3: Perform T-Test ---
t_stat, p_val = ttest_ind(delays_airalpha, delays_betaair)
print(f"\n=== T-TEST: AirAlpha vs BetaAir Delays ===")
print(f"T-statistic = {t_stat:.2f}")
print(f"P-value     = {p_val:.4f}")

if p_val < 0.05:
    print("Result: Reject H0 → Significant difference in average delays.")
else:
    print("Result: Fail to reject H0 → No significant difference in average delays.")

# --- Step 4: Contingency table for Chi-Square Test ---
contingency_table = pd.crosstab(df['Airline'], df['Status'])

print("\n\n=== CHI-SQUARE TEST: Airline vs Status ===")
print("Contingency Table:")
print(contingency_table)

#-- Perform Chi-Square Test ---
chi2, p_val, dof, expected = chi2_contingency(contingency_table)

print(f"\nChi-square statistic = {chi2:.2f}")
print(f"Degrees of freedom   = {dof}")
print(f"P-value              = {p_val:.4f}")
if p_val < 0.05:
    print("\nResult: Reject H0 → Airline and Status are dependent.")
else:
    print("\nResult: Fail to reject H0 → Airline and Status are independent.")

# --- Step 6: Plot histogram of delays ---
plt.figure(figsize=(10,6))
plt.hist(delays_airalpha, bins=15, color='blue', label='AirAlpha')
plt.hist(delays_betaair, bins=15,  color='red', label='BetaAir')

plt.xlabel("Delay (minutes)")
plt.ylabel("Number of Flights")
plt.title("Histogram of Flight Delays by Airline")
plt.legend()
plt.show()