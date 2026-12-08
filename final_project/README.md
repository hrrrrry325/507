# Choosing three states for a headphone listening-event pilot

Which three states should a retailer choose if each event can reach the same number of shoppers? Using Amazon order histories, this project compares how often recent shoppers with no recorded headphone purchase buy headphones for the first time in the following quarter.

Across nine test quarters, states selected by the pooled four-quarter first-purchase rate averaged **6.68 first buyers per 100 prospects**. The median quarterly rate yielded 6.06 and sales volume yielded 5.88. The pooled rule selected **Maryland, Texas and Michigan** for the 2022Q4 pilot.

[Report](report.pdf) · [Notebook](final_project_analysis.ipynb) · [Results](first_purchase_results/)

## Run the analysis

Place the original `amazon-purchases.csv` beside the notebook and run the commands below from that directory. [Download the data from Harvard Dataverse](https://doi.org/10.7910/DVN/YGLYDY)

```sh
python -m pip install -r requirements.txt
python -m nbconvert --to notebook --execute --inplace --ExecutePreprocessor.timeout=300 final_project_analysis.ipynb
```
