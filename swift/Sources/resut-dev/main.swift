import Foundation
import ResutModels

do { try developer(Array(CommandLine.arguments.dropFirst())) } catch {
  FileHandle.standardError.write(Data("resut-dev: \(error)\n".utf8))
  exit(1)
}
