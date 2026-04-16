import pandas as pd
import seaborn as sns
import matplotlib.pyplot as plt
import numpy as np

# 1
df = pd.read_csv("medical_examination.csv")

# 2

df['overweight'] = ((df['weight'] / ((df['height'] / 100) ** 2)) > 25).astype(int)
# 3
# Normalize data by making 0 always good and 1 always bad. If the value of cholesterol or gluc is 1, set the value to 0. If the value is more than 1, set the value to 1.
df["cholesterol"] = df["cholesterol"].apply(lambda x:0 if x == 1 else 1)
df["gluc"] = df["gluc"].apply(lambda x:0 if x == 1 else 1)

# 4 Draw the Categorical Plot in the draw_cat_plot function.
def draw_cat_plot():
    # 5 Create a DataFrame for the cat plot using pd.melt with values from cholesterol, gluc, smoke, alco, active, and overweight in the df_cat variable.
    df_cat = pd.melt(df, id_vars=["cardio"], value_vars=["cholesterol", "gluc", "smoke", "alco", "active", "overweight"])


    # 6 Group and reformat the data in df_cat to split it by cardio. Show the counts of each feature. You will have to rename one of the columns for the catplot to work correctly.
    df_cat["total"] = 1 
    df_cat = df_cat.groupby(["cardio","variable","value"], as_index=False).count()

    # 7 Convert the data into long format and create a chart that shows the value counts of the categorical features using the following method provided by the seaborn library import: sns.catplot().
    sns.set_theme(style="darkgrid")
    fig = sns.catplot(x = "variable", y = "total", data = df_cat, hue="value", kind="bar", 
    col = "cardio").fig


    # 9 Do not modify the next two lines.
    fig.savefig('catplot.png')
    return fig

def draw_scatter_plot():

    fig = sns.replot(x="weight", y="height", hue="active", style="gender", data=df);
    fig.savefig('scatterplot.png')
    return fig


# 10 Draw the Heat Map in the draw_heat_map function.
def draw_heat_map():
    # 11 Clean the data 
    df_heat = df[
        (df['ap_lo'] <= df['ap_hi']) &
        (df['height'] >= df['height'].quantile(0.025)) &
        (df['height'] <= df['height'].quantile(0.975)) &
        (df['weight'] >= df['weight'].quantile(0.025)) &
        (df['weight'] <= df['weight'].quantile(0.975))]

    # 12
    corr = df_heat.corr(method="pearson")

    # 13
    mask = np.triu(np.ones_like(corr, dtype=bool))

    # 14
    fig, ax = plt.subplots(figsize=(12,12))

    # 15
    sns.heatmap(corr, linewidths=1, annot=True, square=True, mask=mask, fmt=".1f",
    center= 0.08, cbar_kws={"shrink":0.5}, ax=ax)

    # 16
    fig.savefig('heatmap.png')
    return fig
