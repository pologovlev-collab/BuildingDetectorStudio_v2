#include "BuildingAnalyzer.h"

#include <opencv2/core/persistence.hpp>
#include <stdexcept>

void exportBuildingsJson(const std::vector<BuildingCandidate> &buildings, const cv::Size &imageSize, const std::string &path){
    if (imageSize.width <= 0 || imageSize.height <= 0){
        throw std::invalid_argument("Image size must be positive");
    }

    cv::FileStorage file(path, cv::FileStorage::WRITE | cv::FileStorage::FORMAT_JSON);

    if (!file.isOpened()){
        throw std::runtime_error("Could not open Json file");
    }

    file << "image_width" << imageSize.width << "image_height" << imageSize.height << "building_count" << static_cast<int>(buildings.size());

    file << "buildings" << "[";

    for (const BuildingCandidate &b : buildings){

        file << "{";

        file << "id" << b.id
             << "area" << b.area
             << "perimeter" << b.perimeter
             << "aspect_ratio" << b.aspectRatio
             << "extent" << b.extent
             << "compactness" << b.compactness
             << "solidity" << b.solidity;

        file << "bounding_box" << "{" << "x" << b.boundingBox.x << "y" << b.boundingBox.y << "width" << b.boundingBox.width << "height" << b.boundingBox.height << "}";

        file << "center" << "{" << "x" << b.center.x << "y" << b.center.y << "}";

        file << "polygon" << "[";
        for (const cv::Point &point : b.polygon){
            file << "{" << "x" << point.x << "y" << point.y << "}";
        }
        file << "]";

        file << "}";
    }
    file << "]";
}