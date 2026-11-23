import os
import sys
import matplotlib.pyplot as plt

if len(sys.argv) != 2 or not os.path.isdir(sys.argv[1]):
    print("Usage: python Distribution.py <directory>")
    sys.exit(1)

plants = {}
total_images = 0

for current, dirs, files in os.walk(sys.argv[1]):
    images = [f for f in files if f.lower().endswith((".jpg", ".png"))]

    if images:
        disease = os.path.basename(os.path.normpath(current))
        plant = disease.split("_")[0].capitalize()

        plants.setdefault(plant, {})[disease] = len(images)
        total_images += len(images)
        print(disease, ":", len(images), "images")

print("\nTotal images:", total_images)

for plant, counts in plants.items():
    plt.figure(figsize=(12, 5))

    plt.subplot(1, 2, 1)
    plt.bar(counts.keys(), counts.values())
    plt.title(plant + " - Images per disease")
    plt.xticks(rotation=45)

    plt.subplot(1, 2, 2)
    plt.pie(counts.values(), labels=counts.keys(), autopct="%1.1f%%")
    plt.title(plant + " - Distribution")

    plt.tight_layout()
    plt.show()
