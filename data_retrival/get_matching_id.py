#Find SAR pairs from dataset
from datetime import timedelta
from hyp3_sdk import HyP3
import asf_search as asf
import json

def get_pairs(id_file):
    # Open the file and load its content
    with open(id_file, "r") as file:
        raw_SAR_labels = json.load(file)

    raw_SAR_labels_flattened = [sample["burst_ids"][0] for sample in raw_SAR_labels]

    inSAR_pairs = []
    counter = 0
    for SAR_label in raw_SAR_labels_flattened:
        print(f"Finding matching files for {SAR_label}")

        try:
            #gets all SAR images with exact same geographical as SAR_label
            same_geo = asf.stack_from_id(SAR_label)
            print(f"Amount found: {len(inSAR_pairs)}, amount checked: {counter}")

            for product in same_geo:
                perp_baseline = product.properties.get("perpendicularBaseline")
                days_apart = product.properties.get("temporalBaseline")

                if days_apart is not None and (6 <= abs(days_apart) <=18) and perp_baseline is not None:
                    #future improvement, get all valid products and choose one with least days apart

                    pair_info = {
                        "reference_scene": SAR_label,
                        "second_scene": product.properties["fileID"],
                        "days_apart": abs(days_apart),
                        "direction": ("past" if days_apart < 0 else "future")
                    }
                    inSAR_pairs.append(pair_info)
                    print(f"Found match with: {product.properties["fileID"]}")
                    break

        except Exception as e:
            print(f"Error for finding inSAR pair for: {SAR_label} {e}")
            continue
        counter+=1
    print(f"Amount of total pairs: {len(inSAR_pairs)}")
    return inSAR_pairs
def remove_dup(inSAR_pairs):
    inSAR_pairs_nodup = []
    seen = set()
    for d in inSAR_pairs:
        # Convert dict items to a frozen, hashable tuple of pairs
        state = tuple(d.items())
        if state not in seen:
            seen.add(state)
            inSAR_pairs_nodup.append(d)
    return inSAR_pairs_nodup
def filter_polarization(inSAR_pairs_nodup):
    #Checking if polarization is OK. Can only be VV or HH and has to match.
    flat_inSAR_reference = [pair['reference_scene'] for pair in inSAR_pairs_nodup]
    flat_inSAR_second = [pair['second_scene'] for pair in inSAR_pairs_nodup]

    valid_inSAR_pairs = []

    for x in range(len(flat_inSAR_reference)):
      result1 = asf.search(granule_list=[flat_inSAR_reference[x]])
      result2 = asf.search(granule_list=[flat_inSAR_second[x]])

      p1 = result1[0].properties['polarization']
      p2 = result2[0].properties['polarization']

      if p1==p2 and (p1 == "HH" or p1== "VV"):
        print(f"match, {p1} and {p2}")
        print(f"Amount found {len(valid_inSAR_pairs)}, amount checked: {x+1}")
        valid_inSAR_pairs.append(inSAR_pairs_nodup[x])
      else:
        print(f"invalid, {p1} and {p2}")
        print(f"Amount found {len(valid_inSAR_pairs)}, amount checked: {x+1}")
    return valid_inSAR_pairs

if __name__ == "__main__":
    print("Getting inSAR pairs")
    inSAR_pairs = get_pairs("Example_inSAR_id_File.json")
    print("Removing duplicates...")
    inSAR_pairs_nodup = remove_dup(inSAR_pairs)
    print("Filtering by polarization")
    valid_inSAR_pairs = filter_polarization(inSAR_pairs_nodup)

    #save our data(in this case, it was for negatives)
    with open("valid_inSAR_pairs.json", "w") as file:
        json.dump(valid_inSAR_pairs, file)
