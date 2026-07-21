import zipfile

with zipfile.ZipFile(
    "inSAR_value_files/zip_files/product_0127.zip"
) as z:

    for name in z.namelist():
        print(name)
