from pathlib import Path
import pandas as pd

class Olist:
    def get_data(self):
        # CSV dosyalarının bulunduğu klasör
        csv_path = Path.home() / ".workintech/olist/data/csv"
        file_paths = list(csv_path.iterdir())

        # Anahtar adlarını temizleme
        key_names = [f.name.replace("olist_", "").replace("_dataset", "").replace(".csv", "")
                     for f in file_paths]

        # Sözlüğü oluşturma
        data = {key: pd.read_csv(path) for key, path in zip(key_names, file_paths)}

        return data   # <-- burası önemli, yoksa None döner

    def ping(self):
        print("pong")
