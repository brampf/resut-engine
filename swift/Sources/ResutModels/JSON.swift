import Foundation
import ResutContracts
import ResutMetal

func uniqueJSON(_ data: Data) throws -> Data {
  do { return try ResutContracts.uniqueJSON(data) } catch {
    throw Failure(String(describing: error))
  }
}
