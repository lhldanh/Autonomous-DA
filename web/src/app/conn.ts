import { createContext, useContext } from "react";
import type { ConnState } from "../api/types";

// The sidebar shows the connection state of the run being viewed.
export const ConnContext = createContext<(c: ConnState) => void>(() => {});
export const useSetConn = (): ((c: ConnState) => void) => useContext(ConnContext);
