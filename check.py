import pymupdf
d = pymupdf.open(r"data\Law-No.-151-OF-2020.pdf")
c = [len(p.get_text().strip()) for p in d]
print("pages", len(c))
print(c)
