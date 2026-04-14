"""
main.py — Master script for AI Medical Image Analysis
Usage:
  python main.py train
  python main.py evaluate
  python main.py predict <path>
  python main.py serve
"""

import sys

def main():
    if len(sys.argv) < 2:
        print(__doc__)
        return

    command = sys.argv[1].lower()

    if command == 'train':
        from src.train import train
        train()

    elif command == 'evaluate':
        from src.evaluate import evaluate_model
        evaluate_model()

    elif command == 'predict':
        if len(sys.argv) < 3:
            print("Usage: python main.py predict <image_path>")
            return

        from src.predict import predict_image, visualize_prediction
        result = predict_image(sys.argv[2])
        print(f"\nDiagnosis: {result['predicted_class']} ({result['confidence']}%)")
        visualize_prediction(sys.argv[2], result)

    elif command == 'serve':
        from app import app, load_model_once
        load_model_once()
        app.run(debug=True, port=5000)

    else:
        print(f"Unknown command: {command}")
        print(__doc__)

if __name__ == '__main__':
    main()