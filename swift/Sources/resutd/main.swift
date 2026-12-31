import Foundation
import ResutEngine
import ResutModels

guard CommandLine.arguments.dropFirst().first == "--serve-local" else {
  FileHandle.standardError.write(Data("Start the Engine with resut start.\n".utf8))
  exit(1)
}
umask(0o077)
do {
  try serveLocal([
    .klein { ImageGenerator($0) }, .z { ImageGenerator($0) },
    .fluxThree(counter: ImageGenerator.fluxCounter) { ImageGenerator($0) },
    .image(true, counter: ImageGenerator.counter) { ImageGenerator($0) },
    .image(false, counter: ImageGenerator.counter) { ImageGenerator($0) },
  ])
} catch {
  FileHandle.standardError.write(Data("resutd: \(error)\n".utf8))
  exit(1)
}
