import pandas as pd


def create_results_table(results):
    return pd.DataFrame(results)


def print_results_table(results):
    df = create_results_table(results)
    print(df.to_string(index=False))
    return df