import pandas as pd
import matplotlib.pyplot as plt
import numpy as np

# Parse the CSV manually due to missing commas in empty column fields
parsed_data = []
with open("gemm_benchmark_results.csv", 'r') as f:
    header = f.readline().strip().split(',')
    for line in f:
        fields = line.strip().split(',')
        if len(fields) == 13: 
            fields.insert(6, '')
        parsed_data.append(fields)

df = pd.DataFrame(parsed_data, columns=header)
df['M'] = df['M'].astype(int)
df['Gflops'] = df['Gflops'].astype(float)

# Calculate performance relative to OpenBLAS (Speedup)
relative_performance = []
for index, row in df.iterrows():
    m_val = row['M']
    ob_gflops = df[(df['M'] == m_val) & (df['Implementation'] == 'OpenBLAS')]['Gflops'].values[0]
    relative_performance.append(row['Gflops'] / ob_gflops)

df['Speedup'] = relative_performance

# Create a pivot table to easily plot a grouped bar chart
pivot_df = df.pivot(index='M', columns='Implementation', values='Speedup')

# Maintain the original order of implementations for the legend/bars
impl_order = df['Implementation'].unique().tolist()
pivot_df = pivot_df[impl_order]

# Plotting the Grouped Bar Chart
ax = pivot_df.plot(kind='bar', figsize=(14, 8), width=0.85, colormap='tab10')

# Add baseline reference line at 1.0x
plt.axhline(1.0, color='black', linestyle='--', alpha=0.7) 

plt.xlabel('Matrix Size (M=N=K)', fontsize=12)
plt.ylabel('Speedup Relative to OpenBLAS (1.0x)', fontsize=12)
plt.title('Relative Performance of GEMM Implementations', fontsize=14)

# Formatting
plt.legend(bbox_to_anchor=(1.02, 1), loc='upper left', title="Implementations")
plt.grid(axis='y', linestyle=':', alpha=0.6)
plt.xticks(rotation=0)  # Keeps the X-axis labels readable
plt.tight_layout()

# Save the plot
plt.savefig('gemm_grouped_barchart.png', dpi=300)