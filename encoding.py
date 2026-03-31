import pickle, zlib, base64

# Charger l'agent sauvegardé précédemment (par exemple agent.pkl)
with open("QAgent.pkl", "rb") as f:
    data = f.read()

# Compresser et encoder en base64
compressed_data = base64.b64encode(zlib.compress(data, 9)).decode('utf-8')
print(compressed_data)
