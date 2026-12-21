import os
import shutil


class DatasetYuklabOlish:
    """Kaggle CLI orqali datasetlarni `save_dir/<nom>` papkasiga yuklab, zip'dan chiqaradi.

    Kaggle kaliti (~/.kaggle/kaggle.json) oldindan sozlangan bo'lishi kerak.
    """

    def __init__(self, save_dir):
        self.save_dir = save_dir
        self.available_datasets = {
            "cars_detection": "kaggle datasets download -d killa92/car-detect-dataset",
            "car_brands": "kaggle datasets download mohamedaziz15/cars-brands-in-egypt",
            "geo_scene": "kaggle datasets download prithivsakthiur/multilabel-geoscenenet-16k",
            "facial_expression": "kaggle datasets download dollyprajapati182/balanced-raf-db-dataset-7575-grayscale",
            "pet_disease": "kaggle datasets download smadive/pet-disease-images",
            "apple_disease": "kaggle datasets download -d killa92/apple-disease-dataset",
            "insects": "kaggle datasets download -d killa92/arthropodia-semantic-segmentation-dataset",
            "crop": "kaggle datasets download -d killa92/crop-disease-image-classification-dataset",
            "dog_breeds": "kaggle datasets download yxshee/dogs-dataset",
            "rice_leaf_disease": "kaggle datasets download -d killa92/rice-leaf-disease-classification-dataset",
            "lentils": "kaggle datasets download -d killa92/lentils-classification-dataset",
            "brain": "kaggle datasets download -d killa92/brain-ct-tumor-classification-dataset",
            "flood": "kaggle datasets download killa92/flood-image-segmentation",
            "fruits": "kaggle datasets download -d killa92/fruits-classification-dataset",
            "aeroscapes": "kaggle datasets download -d killa92/aerospaces-semantic-segmentation-dataset",
            "cardiac": "kaggle datasets download -d killa92/cardiac-semantic-segmentation-dataset",
            "vehicles": "kaggle datasets download -d killa92/vehicle-detection-dataset",
            "cloud": "kaggle datasets download -d killa92/cloud-quality-images-classification-dataset",
            "skin_lesion": "kaggle datasets download -d killa92/skin-lesion-image-ham-classification",
            "comments": "kaggle datasets download -d killa92/comments-nlp-sentiment-analysis-dataset",
            "3d_data": "kaggle datasets download glxslzt/3cla-adni",
            "50_car_brands": "kaggle datasets download yamaerenay/100-images-of-top-50-car-brands",
        }

    def yuklab_olish(self, dataset_name):
        """`dataset_name` datasetini yuklaydi; papka allaqachon bo'lsa, qayta yuklamaydi.

        Yuklash muvaffaqiyatsiz bo'lsa (masalan, Kaggle kaliti yo'q), RuntimeError
        ko'tariladi va bo'sh papka o'chiriladi - aks holda keyingi ishga tushirishda
        bo'sh papka "allaqachon mavjud" deb hisoblanib qolardi.
        """
        assert dataset_name in self.available_datasets, (
            f"Dataset nomi xato! Quyidagilardan birini kiriting:\n{list(self.available_datasets.keys())}"
        )
        url = self.available_datasets[dataset_name]
        if url is None:
            print(f"{dataset_name} uchun hozircha URL mavjud emas.")
            return

        dataset_path = os.path.join(self.save_dir, dataset_name)
        if os.path.isdir(dataset_path) or os.path.isfile(dataset_path + ".csv"):
            print(f"Dataset allaqachon mavjud: {dataset_path}")
            return

        print(f"{dataset_name} dataset yuklab olinmoqda...")
        archive_dir = os.path.join(self.save_dir, url.split("/")[-1])
        os.makedirs(archive_dir, exist_ok=True)

        exit_code = os.system(f"{url} -p {archive_dir}")
        if exit_code != 0:
            shutil.rmtree(archive_dir, ignore_errors=True)
            raise RuntimeError(
                f"{dataset_name} yuklab olinmadi (kaggle buyrug'i kodi: {exit_code}). "
                "Kaggle kaliti (~/.kaggle/kaggle.json) va internetni tekshiring."
            )

        zip_path = os.path.join(archive_dir, f"{url.split('/')[-1]}.zip")
        if os.path.exists(zip_path):
            shutil.unpack_archive(zip_path, archive_dir)
            os.remove(zip_path)

        if not os.path.exists(dataset_path):
            os.rename(archive_dir, dataset_path)

        print(f"{dataset_name} dataset {dataset_path} ga muvaffaqiyatli yuklab olindi!")


if __name__ == "__main__":
    yuklaboluvchi = DatasetYuklabOlish(save_dir="datasetlar")
    yuklaboluvchi.yuklab_olish("rice_leaf_disease")  # classification
    yuklaboluvchi.yuklab_olish("flood")              # semantic segmentation
