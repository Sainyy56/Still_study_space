import Foundation
import Vision

guard CommandLine.arguments.count == 2 else { exit(2) }
let url = URL(fileURLWithPath: CommandLine.arguments[1])
let request = VNRecognizeTextRequest()
request.recognitionLevel = .accurate
request.recognitionLanguages = ["en-US"]
request.usesLanguageCorrection = true
do {
    try VNImageRequestHandler(url: url, options: [:]).perform([request])
    for observation in request.results ?? [] {
        if let text = observation.topCandidates(1).first?.string {
            print(text)
        }
    }
} catch {
    FileHandle.standardError.write(Data("OCR failed: \(error)\n".utf8))
    exit(1)
}
