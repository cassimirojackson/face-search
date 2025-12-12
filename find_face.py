import face_recognition

from database import get_faces_collection


def find_similar_faces(query_image_path, n_results=5):
    collection = get_faces_collection()
    image = face_recognition.load_image_file(query_image_path)
    face_encoding = face_recognition.face_encodings(image)[0]
    results = []

    if face_encoding.any():
        results = collection.query(
            query_embeddings=[face_encoding.tolist()],
            n_results=n_results
        )

    return results

if __name__ == '__main__':
    face_of_interest = '/Users/jackson/Workspaces/Experiments/face-search/photos/person.png'
    results = find_similar_faces(face_of_interest)
    print(results)