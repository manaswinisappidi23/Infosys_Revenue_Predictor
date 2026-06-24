import pandas as pd
import matplotlib.pyplot as plt

df = pd.read_csv("quarterly_results.csv")

plt.figure(figsize=(8,5))
plt.plot(df["Quarter"], df["Revenue"], marker="o")
plt.title("Infosys Quarterly Revenue Trend")
plt.xlabel("Quarter")
plt.ylabel("Revenue (₹ Crores)")
plt.grid(True)
plt.show()