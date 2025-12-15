p = "app_streamlit.py"
with open(p, "rb") as f:
    b = f.read()

b2 = b.replace(b"\x00", b"")

with open(p, "wb") as f:
    f.write(b2)

print("OK - null bytes removidos")
