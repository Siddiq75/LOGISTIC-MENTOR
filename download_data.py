import requests
import os

os.makedirs(
    "data",
    exist_ok=True
)

datasets={

"Iris":
"https://raw.githubusercontent.com/mwaskom/seaborn-data/master/iris.csv",

"Wine":
"https://raw.githubusercontent.com/plotly/datasets/master/winequality-red.csv",

"Diabetes":
"https://raw.githubusercontent.com/jbrownlee/Datasets/master/pima-indians-diabetes.data.csv"

}


for name,url in datasets.items():

    try:

        response=requests.get(url)

        if response.status_code==200:

            filename=name.replace(
                " ",
                "_"
            )

            path=f"data/{filename}.csv"

            with open(
                path,
                "wb"
            ) as f:

                f.write(
                    response.content
                )

            print(
                f"{name} downloaded successfully"
            )

        else:

            print(
                f"Failed downloading {name}"
            )

    except Exception as e:

        print(
            f"Error:{e}"
        )

print("\nAll datasets ready.")