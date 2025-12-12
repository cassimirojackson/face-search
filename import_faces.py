import os
from pathlib import Path
from uuid import uuid4

import face_recognition
from PIL import Image

from database import get_faces_collection

CURRENT_DIR = Path(__file__).parent.absolute()
RAW_PHOTOS_DIR = os.path.join(CURRENT_DIR, 'debug', 'raw')
FACES_PHOTOS_DIR = os.path.join(CURRENT_DIR, 'debug', 'face')


if __name__ == '__main__':
    collection = get_faces_collection()

    with os.scandir(RAW_PHOTOS_DIR) as entries:
        for entry in entries:
            if entry.is_file():
                image = face_recognition.load_image_file(entry.path)
                face_locations = face_recognition.face_locations(image)

                if not face_locations:
                    continue

                face_encodings = face_recognition.face_encodings(image, face_locations)

                faces_dir = Path(
                    os.path.join(FACES_PHOTOS_DIR, entry.name)
                )
                faces_dir.mkdir(parents=True, exist_ok=True)

                for index, (top, right, bottom, left) in enumerate(face_locations):
                    face_array = image[top:bottom, left:right]
                    face_img = Image.fromarray(face_array)
                    face_encoding = face_encodings[index]
                    face_id = uuid4().hex
                    face_path = os.path.join(faces_dir.absolute(),f'face_{index}.jpg')

                    face_img.save(face_path)

                    collection.add(
                        ids=[face_id],
                        embeddings=[face_encoding.tolist()],
                        metadatas=[{"image_path": face_path}]
                    )

                print(f'Processed {entry.name} with {len(face_locations)} faces')
