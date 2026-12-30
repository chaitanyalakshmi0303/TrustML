import unittest
import numpy as np
from sklearn.datasets import load_wine
from trustml import core, data
from trustml.csv_io import read_csv_bytes

class CsvTest(unittest.TestCase):
    def test_encodings_and_delimiters(self):
        for enc in ("utf-8", "utf-8-sig", "cp1252", "latin1", "utf-16"):
            for d in (",", ";", "\t"):
                df, info = read_csv_bytes(f"name{d} x \nNúñez{d}1.5\nb{d}NA\n".encode(enc))
                self.assertEqual((list(df.columns), df.name[0], info["delimiter"]), (["name", "x"], "Núñez", d))
                self.assertTrue(np.isnan(df.x[1]))

    def test_mixed_values(self):
        df, _ = read_csv_bytes(b"id;price;mix\n007;1,5;3\n008;2,25;abc\n\x1a")
        self.assertEqual((df.id[0], df.price[1], df.mix[0]), ("007", 2.25, "3"))

    def test_malformed(self):
        for raw in (b"", b"a,b\n", b"a,b\n1,2,3\n", b'a,b\n"1,2\n', b"PK\x03\x04\x00", bytes(range(32)) * 5):
            with self.assertRaises(ValueError, msg=raw):
                read_csv_bytes(raw)

    def test_real_unrelated_dataset(self):
        wine = load_wine(as_frame=True).data
        df, _ = read_csv_bytes(wine.to_csv(index=False, sep=";").encode("cp1252"))
        self.assertEqual(df.shape, wine.shape)
        self.assertIsNone(data.match_features(df, list(core.load_data()[0].columns))[0])
        psi, skipped = data.compare(df, df)
        self.assertEqual((len(psi), skipped), (13, []))
        self.assertLess(psi.max(), 0.01)

    def test_renamed_model_columns(self):
        X = core.load_data()[0].head(60)
        renamed = X.rename(columns=lambda c: " " + c.upper().replace(" ", "_"))
        renamed.iloc[0, 0] = np.nan
        df, _ = read_csv_bytes(renamed.to_csv(index=False).encode())
        rows, missing = data.match_features(df, list(X.columns))
        self.assertEqual((missing, int(data.usable_rows(rows).sum())), ([], 59))
