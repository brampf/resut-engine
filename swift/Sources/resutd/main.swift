import Foundation
import ResutEngine
import ResutModels

guard CommandLine.arguments.dropFirst().first == "--serve-local" else {
  FileHandle.standardError.write(Data("Start the Engine with resut start.\n".utf8))
  exit(1)
}
umask(0o077)
do { try serveLocal { KleinGenerator() } } catch {
  FileHandle.standardError.write(Data("resutd: \(error)\n".utf8))
  exit(1)
}
