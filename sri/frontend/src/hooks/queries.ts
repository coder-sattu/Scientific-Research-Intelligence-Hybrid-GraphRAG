import { useQuery } from "@tanstack/react-query";
import { api } from "../services/api";

export const useHardware = (refetchMs = 5000) =>
  useQuery({ queryKey: ["hardware"], queryFn: api.hardware, refetchInterval: refetchMs });
export const useDashboard = () => useQuery({ queryKey: ["dashboard"], queryFn: api.dashboard, refetchInterval: 15000 });
export const useOverview = () => useQuery({ queryKey: ["overview"], queryFn: api.overview });
export const useFacets = () => useQuery({ queryKey: ["facets"], queryFn: api.facets, staleTime: 60_000 });
