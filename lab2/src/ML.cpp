#include <iostream>
#include <sstream>
#include <vector>

#include "Config.h"
#include "Model.h"
#include "Types.h"
#include "Utils.h"
#include "layers/Convolutional.h"
//#include "layers/Dense.h"
//#include "layers/Layer.h"
//#include "layers/MaxPooling.h"
//#include "layers/Softmax.h"
//#include "layers/FlattenLayer.h"
#ifdef ZEDBOARD
#include <file_transfer/file_transfer.h>
#endif

namespace ML {

// Build our ML toy model
Model buildToyModel(const Path modelPath) {
    Model model;
    logInfo("--- Building Toy Model ---");

    // --- Conv 1: L1 ---
    // Input shape: 64x64x3
    // Output shape: 60x60x32

    // You can pick how you want to implement your layers, both are allowed:

    // LayerParams conv1_inDataParam(sizeof(fp32), {64, 64, 3});
    // LayerParams conv1_outDataParam(sizeof(fp32), {60, 60, 32});
    // LayerParams conv1_weightParam(sizeof(fp32), {5, 5, 3, 32}, modelPath / "conv1_weights.bin");
    // LayerParams conv1_biasParam(sizeof(fp32), {32}, modelPath / "conv1_biases.bin");
    // auto conv1 = new ConvolutionalLayer(conv1_inDataParam, conv1_outDataParam, conv1_weightParam, conv1_biasParam);

    model.addLayer<ConvolutionalLayer>(
        LayerParams{sizeof(fp32), {64, 64, 3}},                                    // Input Data
        LayerParams{sizeof(fp32), {60, 60, 32}},                                   // Output Data
        LayerParams{sizeof(fp32), {5, 5, 3, 32}, modelPath / "conv1_weights.bin"}, // Weights
        LayerParams{sizeof(fp32), {32}, modelPath / "conv1_biases.bin"}            // Bias
    );
    // --- Conv 2: L2 ---
    // Input shape: 60x60x32
    // Output shape: 56x56x32

    model.addLayer<ConvolutionalLayer>(
        LayerParams{sizeof(fp32), {60, 60, 32}},                                    // Input Data
        LayerParams{sizeof(fp32), {56, 56, 32}},                                   // Output Data
        LayerParams{sizeof(fp32), {5, 5, 32, 32}, modelPath / "conv2_weights.bin"}, // Weights
        LayerParams{sizeof(fp32), {32}, modelPath / "conv2_biases.bin"}            // Bias
    );
    // --- MPL 1: L3 ---
    // Input shape: 56x56x32
    // Output shape: 28x28x32

    model.addLayer<MaxPoolingLayer>(
        LayerParams{sizeof(fp32), {56, 56, 32}},                                    // Input Data
        LayerParams{sizeof(fp32), {28, 28, 32}},                                   // Output Data
        LayerParams{sizeof(fp32), {2, 2}, modelPath / "mpl1_weights.bin"}           // Weights
    );
    // --- Conv 3: L4 ---
    // Input shape: 28x28x32
    // Output shape: 26x26x64
    
    model.addLayer<ConvolutionalLayer>(
        LayerParams{sizeof(fp32), {28, 28, 32}},                                    // Input Data
        LayerParams{sizeof(fp32), {26, 26, 64}},                                   // Output Data
        LayerParams{sizeof(fp32), {3, 3, 32, 64}, modelPath / "conv3_weights.bin"}, // Weights Changed from 5,5 cause fuck me thats why
        LayerParams{sizeof(fp32), {64}, modelPath / "conv3_biases.bin"}            // Bias
    );
  
    // --- Conv 4: L5 ---
    // Input shape: 26x26x64
    // Output shape: 24x24x64
    model.addLayer<ConvolutionalLayer>(
        LayerParams{sizeof(fp32), {26, 26, 64}},                                   // Input Data
        LayerParams{sizeof(fp32), {24, 24, 64}},                                   // Output Data
        LayerParams{sizeof(fp32), {3, 3, 64, 64}, modelPath / "conv4_weights.bin"}, // Weights Changed from 5,5 cause fuck me thats why
        LayerParams{sizeof(fp32), {64}, modelPath / "conv4_biases.bin"}            // Bias
    );

    // --- MPL 2: L6 ---
    // Input shape: 24x24x64
    // Output shape: 12x12x64

    model.addLayer<MaxPoolingLayer>(
        LayerParams{sizeof(fp32), {24, 24, 64}},                                    // Input Data
        LayerParams{sizeof(fp32), {12, 12, 64}},                                   // Output Data
        LayerParams{sizeof(fp32), {2, 2}, modelPath / "mpl2_weights.bin"}           // Weights
    );
    // --- Conv 5: L7 ---
    // Input shape: 12x12x64
    // Output shape: 10x10x64

    model.addLayer<ConvolutionalLayer>(
        LayerParams{sizeof(fp32), {12, 12, 64}},                                   // Input Data
        LayerParams{sizeof(fp32), {10, 10, 64}},                                   // Output Data
        LayerParams{sizeof(fp32), {3, 3, 64, 64}, modelPath / "conv5_weights.bin"}, // Weights Changed from 5,5 cause fuck me thats why
        LayerParams{sizeof(fp32), {64}, modelPath / "conv5_biases.bin"}            // Bias
    );
    // --- Conv 6: L8 ---
    // Input shape: 10x10x64
    // Output shape: 8x8x128

    model.addLayer<ConvolutionalLayer>(
        LayerParams{sizeof(fp32), {10, 10, 64}},                                   // Input Data
        LayerParams{sizeof(fp32), {8, 8, 128}},                                    // Output Data
        LayerParams{sizeof(fp32), {3, 3, 64, 128}, modelPath / "conv6_weights.bin"}, // Weights Changed from 5,5 cause fuck me thats why
        LayerParams{sizeof(fp32), {128}, modelPath / "conv6_biases.bin"}            // Bias
    );

    // --- MPL 3: L9 ---
    // Input shape: 8x8x128
    // Output shape: 4x4x128
    model.addLayer<MaxPoolingLayer>(
        LayerParams{sizeof(fp32), {8, 8, 128}},                                     // Input Data
        LayerParams{sizeof(fp32), {4, 4, 128}},                                    // Output Data
        LayerParams{sizeof(fp32), {2, 2}, modelPath / "mpl3_weights.bin"}           // Weights
    );
    // --- Flatten 1: L10 ---
    // Input shape: 4x4x128
    // Output shape: 2048

    // --- Dense 1: L11 ---
    // Input shape: 4x4x128 -> flatten to 2048
    // Output shape: 256
    model.addLayer<DenseLayer>(
        LayerParams{sizeof(fp32), {4, 4, 128}},                                    // Input Data (flattened implicitly before multiply)
        LayerParams{sizeof(fp32), {256}},                                         // Output Data
        LayerParams{sizeof(fp32), {2048, 256}, modelPath / "dense1_weights.bin"}, // Weights
        LayerParams{sizeof(fp32), {256}, modelPath / "dense1_biases.bin"},       // Bias
        DenseLayer::ActivationType::RELU                                           // Activation
    );
    // --- Dense 2: L12 ---
    // Input shape: 256
    // Output shape: 200
    model.addLayer<DenseLayer>(
        LayerParams{sizeof(fp32), {256}},                                         // Input Data
        LayerParams{sizeof(fp32), {200}},                                         // Output Data
        LayerParams{sizeof(fp32), {256, 200}, modelPath / "dense2_weights.bin"}, // Weights
        LayerParams{sizeof(fp32), {200}, modelPath / "dense2_biases.bin"},      // Bias
        DenseLayer::ActivationType::SOFTMAX                                       // Activation
    );

    // --- Softmax 1: L13 ---
    // Input shape: 200
    // Output shape: 200
    
    return model;
}
/*
void runBasicTest(const Model& model, const Path& basePath) {
    logInfo("--- Running Basic Test ---");

    // Load an image
    LayerData img = {{sizeof(fp32), {64, 64, 3}, "./data/image_0.bin"}};
    img.loadData();

    // Compare images
    std::cout << "Comparing image 0 to itself (max error): " << img.compare<fp32>(img) << std::endl
              << "Comparing image 0 to itself (T/F within epsilon " << ML::Config::EPSILON << "): " << std::boolalpha
              << img.compareWithin<fp32>(img, ML::Config::EPSILON) << std::endl;

    // Test again with a modified copy
    std::cout << "\nChange a value by 0.1 and compare again" << std::endl;
    
    LayerData imgCopy = img;
    imgCopy.get<fp32>(0) += 0.1;

    // Compare images
    img.compareWithinPrint<fp32>(imgCopy);

    // Test again with a modified copy
    log("Change a value by 0.1 and compare again...");
    imgCopy.get<fp32>(0) += 0.1;

    // Compare Images
    img.compareWithinPrint<fp32>(imgCopy);
}
*/
void runBasicTest(const Model& model, const Path& basePath) {
    logInfo("--- Running Basic Test ---");

    // Load an image
    LayerData img = {{sizeof(fp32), {64, 64, 3}, "./data/image_0.bin"}};
    img.loadData();

    // Compare images
    std::cout << "Comparing image 0 to itself (max error): " << img.compare<fp32>(img) << std::endl
              << "Comparing image 0 to itself (T/F within epsilon " << ML::Config::EPSILON << "): " << std::boolalpha
              << img.compareWithin<fp32>(img, ML::Config::EPSILON) << std::endl;

    // Test again with a modified copy
    std::cout << "\nChange a value by 0.1 and compare again" << std::endl;
    
    LayerData imgCopy = img;
    imgCopy.get<fp32>(0) += 0.1;

    // Compare images
    img.compareWithinPrint<fp32>(imgCopy);

    // Test again with a modified copy
    log("Change a value by 0.1 and compare again...");
    imgCopy.get<fp32>(0) += 0.1;

    // Compare Images
    img.compareWithinPrint<fp32>(imgCopy);
}
/*
void runLayerTest(const std::size_t layerNum, const Model& model, const Path& basePath) {
    // Load an image
    logInfo(std::string("--- Running Layer Test ") + std::to_string(layerNum) + "---");

    // Construct a LayerData object from a LayerParams one
    // LayerData img(model[layerNum].getInputParams(), test_image_files[layerNum].first);
    dimVec inDims = {64, 64, 3};
    LayerData img({sizeof(fp32), inDims, basePath / "image_0.bin"});
    img.loadData();

    Timer timer("Layer Inference");

    // Run inference on the model
    timer.start();
    const LayerData& output = model.inferenceLayer(img, layerNum, Layer::InfType::NAIVE);
    timer.stop();

    // Compare the output
    // Construct a LayerData object from a LayerParams one
    LayerData expected(output.getParams(), basePath / "image_0_data" / "layer_0_output.bin");
    expected.loadData();
    // Debug: print first few elements of actual vs expected to inspect differences
    std::cout << "--- Debug: first 20 elements of actual output ---" << std::endl;
    size_t flat = output.getParams().flat_count();
    for (size_t i = 0; i < 20 && i < flat; ++i) {
        std::cout << i << ": " << output.get<fp32>(i) << std::endl;
    }
    std::cout << "--- Debug: first 20 elements of expected output ---" << std::endl;
    size_t flatExp = expected.getParams().flat_count();
    for (size_t i = 0; i < 20 && i < flatExp; ++i) {
        std::cout << i << ": " << expected.get<fp32>(i) << std::endl;
    }

    output.compareWithinPrint<fp32>(expected);
}
*/

void runLayerTest(const std::size_t layerNum, const Model& model, const Path& basePath) {
    // Load an image
    logInfo(std::string("--- Running Layer Test ") + std::to_string(layerNum) + "---");

    // Construct a LayerData object from a LayerParams one
    // LayerData img(model[layerNum].getInputParams(), test_image_files[layerNum].first);
    dimVec inDims = {64, 64, 3};
    LayerData img({sizeof(fp32), inDims, basePath / "image_0.bin"});
    img.loadData();

    Timer timer("Layer Inference");

    // Run inference on the model
    timer.start();
    const LayerData& output = model.inferenceLayer(img, layerNum, Layer::InfType::NAIVE);
    timer.stop();

    // Compare the output
    // Construct a LayerData object from a LayerParams one
    LayerData expected(output.getParams(), basePath / "image_0_data" / "layer_0_output.bin");
    expected.loadData();
    output.compareWithinPrint<fp32>(expected);
}

void runInferenceTest(const Model& model, const Path& basePath) {
    // Load an image
    logInfo("--- Running Inference Test ---");

    // Construct a LayerData object from a LayerParams one
    LayerData img(model[0].getInputParams(), basePath / "image_0.bin");
    img.loadData();

    Timer timer("Full Inference");

    // Run inference on the model
    timer.start();
    const LayerData& output = model.inference(img, Layer::InfType::NAIVE);
    timer.stop();

    // Compare the output
    // Construct a LayerData object from a LayerParams one
    LayerData expected(model.getOutputLayer().getOutputParams(), basePath / "image_0_data" / "layer_0_output.bin");
    expected.loadData();
    output.compareWithinPrint<fp32>(expected);
}
//CHAT. I WAS NOT WRITING A TEST CASE NGL
// Separate progressive layer-by-layer validation that uses the actual input/output shapes for
// each stage. This keeps the original test code available for reference while allowing step-by-step
// validation as each layer is implemented.
void runProgressiveLayerTests(const Model& model, const Path& basePath) {
    logInfo("--- Running Progressive Layer Tests ---");

    // The dataset includes a separate flattened reference output before the dense layers, but the
    // framework has no explicit FLATTEN layer type. That means the dense head references are offset
    // by one compared to the in-memory layer numbering used here.
    auto expectedRefForLayer = [&](const std::size_t layerNum) {
        std::ostringstream expectedPath;
        const std::size_t refLayerNum = (layerNum >= 9) ? (layerNum + 1) : layerNum;
        expectedPath << basePath << "/image_0_data/layer_" << refLayerNum << "_output.bin";
        return expectedPath.str();
    };

    std::vector<LayerData> stageInputs;
    stageInputs.emplace_back(model[0].getInputParams(), basePath / "image_0.bin");
    stageInputs.back().loadData();

    for (std::size_t layerNum = 0; layerNum < model.getNumLayers(); ++layerNum) {
        LayerData& input = stageInputs.back();

        logInfo(std::string("--- Running Layer Test ") + std::to_string(layerNum) + " (progressive) ---");

        Timer timer("Layer Inference");
        timer.start();
        const LayerData& output = model.inferenceLayer(input, static_cast<int>(layerNum), Layer::InfType::NAIVE);
        timer.stop();

        const Path expectedFile = expectedRefForLayer(layerNum);
        LayerData expected(output.getParams(), expectedFile);
        expected.loadData();

        std::cout << "Layer " << layerNum << " input shape: ";
        for (std::size_t i = 0; i < input.getParams().dims.size(); ++i) {
            std::cout << input.getParams().dims[i] << (i + 1 < input.getParams().dims.size() ? "x" : "");
        }
        std::cout << " -> output shape: ";
        for (std::size_t i = 0; i < output.getParams().dims.size(); ++i) {
            std::cout << output.getParams().dims[i] << (i + 1 < output.getParams().dims.size() ? "x" : "");
        }
        std::cout << std::endl;

        output.compareWithinPrint<fp32>(expected);

        if (layerNum + 1 < model.getNumLayers()) {
            stageInputs.emplace_back(output);
        }
    }
}

void runTests() {
    // Base input data path (determined from current directory of where you are running the command)
    Path basePath("data");  // May need to be altered for zedboards loading from SD Cards

    // Build the model and allocate the buffers
    Model model = buildToyModel(basePath / "model");
    model.allocLayers();

    // Legacy tests kept for reference while incrementally implementing each layer.
    // runBasicTest(model, basePath);
    // runLayerTest(0, model, basePath);
    // runLayerTest(1, model, basePath);
    // runInferenceTest(model, basePath);

    // New progressive validation flow AI generated. Something to check as I added things layer by layer
    runProgressiveLayerTests(model, basePath);

    // Clean up
    model.freeLayers();
    std::cout << "\n\n----- ML::runTests() COMPLETE -----\n";
}

} // namespace ML

#ifdef ZEDBOARD
extern "C"
int main() {
    try {
        static FATFS fatfs;
        if (f_mount(&fatfs, "/", 1) != FR_OK) {
            throw std::runtime_error("Failed to mount SD card. Is it plugged in?");
        }
        ML::runTests();
    } catch (const std::exception& e) {
        std::cerr << "\n\n----- EXCEPTION THROWN -----\n" << e.what() << '\n';
    }
    std::cout << "\n\n----- STARTING FILE TRANSFER SERVER -----\n";
    FileServer::start_file_transfer_server();
}
#else
int main() {
    ML::runTests();
}
#endif