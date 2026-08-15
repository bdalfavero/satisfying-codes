import pickle
import json
import stim

with open("surface_codes.pkl", "rb") as f:
	codes = pickle.load(f)
print(f"Read {len(codes)} codes.")

all_code_strs = []
for code in codes:
	strs = [str(stab) for stab in code]
	all_code_strs.append(strs)

with open("surface_codes.json", "w") as f:
	json.dump(all_code_strs, f)

