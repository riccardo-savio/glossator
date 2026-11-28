import { useState } from "react";
import { createBrowserRouter, Link, RouterProvider, type RouteObject } from "react-router";
import { AskPage } from "./ask/AskPage";
import { Shell } from "./layout/Shell";
import { RunPage } from "./runs/RunPage";

function NotFound() {
  return (
    <section>
      <h1>Page not found</h1>
      <p>
        <Link to="/">Ask a new question</Link>
      </p>
    </section>
  );
}

export const routes: RouteObject[] = [
  {
    element: <Shell />,
    children: [
      { index: true, element: <AskPage /> },
      { path: "runs/:runId", element: <RunPage /> },
      { path: "*", element: <NotFound /> },
    ],
  },
];

export function App() {
  // Created on mount, not on import, so tests can import `routes` without a browser router.
  const [router] = useState(() => createBrowserRouter(routes, { basename: "/ui" }));
  return <RouterProvider router={router} />;
}
