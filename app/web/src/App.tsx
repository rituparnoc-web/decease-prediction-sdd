import { useEffect, useMemo, useState } from "react";
import { ApiProvider, useApi } from "./api/ApiContext";
import { createApiClient, describeApiError, type ApiClient } from "./api/client";
import { AppShell } from "./components/AppShell";
import { Alert, Button, SkeletonBlock } from "./components/ui";
import { useRoute } from "./lib/route";
import { useResource } from "./lib/useResource";
import { AboutPage } from "./pages/AboutPage";
import { InferencePage } from "./pages/InferencePage";
import { ModelInformationPage } from "./pages/ModelInformationPage";
import { OverviewPage } from "./pages/OverviewPage";

function Playground() {
  const api = useApi();
  const route = useRoute();
  const [catalog, reloadCatalog] = useResource("catalog", () => api.getTasks());
  const [lastTaskId, setLastTaskId] = useState<string | null>(null);

  useEffect(() => {
    if (route.taskId) setLastTaskId(route.taskId);
  }, [route.taskId]);

  let content;
  if (route.page === "about") {
    content = <AboutPage />;
  } else if (catalog.status === "success") {
    const data = catalog.data;
    content =
      route.page === "overview" ? (
        <OverviewPage catalog={data} />
      ) : route.page === "inference" ? (
        <InferencePage catalog={data} taskId={route.taskId} />
      ) : (
        <ModelInformationPage catalog={data} taskId={route.taskId ?? lastTaskId} />
      );
  } else if (catalog.status === "error") {
    const info = describeApiError(catalog.error);
    content = (
      <div className="container page">
        <div className="card state-card">
          <Alert
            tone="error"
            role="alert"
            title={info.title}
            actions={
              <Button type="button" onClick={reloadCatalog}>
                Try again
              </Button>
            }
          >
            <p>{info.message}</p>
            <p className="alert__hint">{info.hint}</p>
          </Alert>
        </div>
      </div>
    );
  } else {
    content = (
      <div className="container page">
        <div className="card state-card">
          <p className="state-card__title">Connecting to the local playground server&hellip;</p>
          <SkeletonBlock lines={4} label="Loading the available tasks" />
        </div>
      </div>
    );
  }

  return (
    <AppShell route={route} selectedTaskId={route.taskId ?? lastTaskId}>
      {content}
    </AppShell>
  );
}

export function App({ client }: { client?: ApiClient }) {
  const api = useMemo(() => client ?? createApiClient(), [client]);
  return (
    <ApiProvider client={api}>
      <Playground />
    </ApiProvider>
  );
}
