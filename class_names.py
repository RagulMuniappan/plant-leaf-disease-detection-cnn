import os


class Dataset:
    def __init__(self, path):
        self.folders = []

        # Loop through items inside the dataset directory
        for name in os.listdir(path):
            full_path = os.path.join(path, name)

            # Check if the item is a directory
            if os.path.isdir(full_path):
                self.folders.append(name)


# Run only when this file is executed directly
if __name__ == "__main__":
    dataset_path = r"C:/project_source_code/plant-leaf-disease-detection-cnn/dataset/train"
    data = Dataset(dataset_path)
    print(data.folders)
