import numpy as np
import cv2 as cv
import matplotlib.pyplot as plt
import argparse

# Inputs
def main():
    parser = argparse.ArgumentParser(description='Visualize o feature matching e o stitching de duas imagens.')
    parser.add_argument('--img1', type=str, default='imgs\img1.jpeg', help='Caminho da primeira imagem.')
    parser.add_argument('--img2', type=str, default='imgs\img2.jpeg', help='Caminho da segunda imagem.')
    parser.add_argument('--FLANN', action='store_true', help='Escolha FLANN para o feature matching.')
    parser.add_argument('--no-FLANN', action='store_false', dest='FLANN', help='Escolha BruteForce para o feature matching.')
    parser.add_argument('--Lowe', action='store_true', help='Use Lowe\'s rate test no feature matching.')
    parser.add_argument('--no-Lowe', action='store_false', dest='Lowe', help='Não use Lowe\'s rate test.')
    parser.add_argument('--RANSAC', action='store_true', help='Use RANSAC no feature matching.')
    parser.add_argument('--no-RANSAC', action='store_false', dest='RANSAC', help='Não use RANSAC.')
    parser.add_argument('--LinearStitching', action='store_true', help='Use stitching linear.')
    parser.add_argument('--no-LinearStitching', action='store_false', dest='LinearStitching', help='Use um stitching melhor.')

    args = parser.parse_args()


    # Ler imagem
    img1 = cv.imread(args.img1)
    img2 = cv.imread(args.img2)

    img1_gray = np.float32(cv.cvtColor(img1, cv.COLOR_BGR2GRAY))
    img2_gray = np.float32(cv.cvtColor(img2, cv.COLOR_BGR2GRAY))


    # Feature extraction
    dst1 = cv.cornerHarris(img1_gray, 2, 3, 0.06)
    dst2 = cv.cornerHarris(img2_gray, 2, 3, 0.06)


    # Feature matching (BruteForce vs FLANN)
    if args.FLANN:
        flann_matcher = cv.DescriptorMatcher_create(cv.DescriptorMatcher_FLANNBASED)
        matches = flann_matcher.knnMatch(dst1, dst2, 2)
    else:
        ...

    print(args.Lowe)
    # Lowe's rate test
    if args.Lowe:
        good_matches = []
        for match_pair in matches:
            if len(match_pair) == 2:
                m, n = match_pair
                if m.distance < 0.75 * n.distance:
                    good_matches.append(m)
    else:
        good_matches = [m[0] for m in matches if len(m) > 0]
    
    print(len(good_matches))


    # Stitching




if "__main__" == __name__:
    main()
